"""SAM 3D Body (ViT-H) inference with ONNX Runtime + NumPy; no PyTorch required.

Weights: Meta "SAM License" (commercial use allowed, military use prohibited). The graph schedule follows
facebookresearch/sam-3d-body; ONNX export by KitsuMate/sam-3d-body-onnx.
"""
import os
import cv2
import numpy as np
from .mhr import MHR, decode_body, HAND_PARAMS
from .rot import euler_to_mat, mat_to_euler, normalize

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
S = 512
WRIST_IDX = [41, 43, 42, 31, 33, 32]          # left xzy, right xzy inside body_pose


def _aspect(w, h, a):
    return (w, w / a) if w > h * a else (h * a, h)


def make_crop(img, box, pad):
    x0, y0, x1, y1 = box
    w, h = _aspect((x1 - x0) * pad, (y1 - y0) * pad, 0.75)
    size = max(_aspect(w, h, 1.0))
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    k = S / size
    A = np.array([[k, 0, S / 2 - k * c[0]], [0, k, S / 2 - k * c[1]]])
    flags = cv2.INTER_LINEAR
    if k < 0.5:                                # large person: low-pass first so detail does not alias
        img = cv2.GaussianBlur(img, (0, 0), 0.4 / k)
    crop = cv2.warpAffine(img, A, (S, S), flags=flags)
    return crop, A, c, size


class SAM3D:
    def __init__(self, folder, make_session, batch=1):
        self.mhr = MHR(folder)
        s = lambda n: make_session(os.path.join(folder, n + '.onnx'))
        self.backbone = s('vith_backbone_fp16')
        self.g = {}
        for k in ('body', 'hand'):
            self.g[k] = dict(init=s(f'token_initializer_{k}_fp32'), layers=[s(f'decoder_{k}_layer{i}_fp32') for i in range(6)],
                             norm=s(f'decoder_{k}_final_norm_fp32'), head=s(f'raw_head_{k}_fp32'), upd=s(f'keypoint_updater_{k}_fp32'))
        self.boxhead = s('hand_box_head_fp32')
        self.half = 'float16' in self.backbone.get_inputs()[0].type
        self.batch = max(1, batch)

    def sessions(self):
        return [self.backbone]

    # -- preparation -------------------------------------------------------------------------------------------
    def prepare(self, imgs, boxes, Ks, pad):
        n = len(imgs)
        x = np.empty((n, 3, S, 384), np.float32)
        A = np.empty((n, 2, 3)); C = np.empty((n, 2)); size = np.empty(n)
        for i, (im, b) in enumerate(zip(imgs, boxes)):
            crop, A[i], C[i], size[i] = make_crop(im, b, pad)
            x[i] = ((crop[:, 64:-64].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
        f, cx, cy = Ks[:, 0, 0], Ks[:, 0, 2], Ks[:, 1, 2]
        gx, gy = np.meshgrid(np.arange(S, dtype=float), np.arange(S, dtype=float))
        ray = np.stack([(gx[None] - A[:, 0, 2, None, None]) / A[:, 0, 0, None, None], (gy[None] - A[:, 1, 2, None, None]) / A[:, 1, 1, None, None]], 1)
        ray = (ray - np.stack([cx, cy], -1)[:, :, None, None]) / f[:, None, None, None]
        cond = np.stack([(C[:, 0] - cx) / f, (C[:, 1] - cy) / f, size / f], -1)
        return dict(x=x, A=A, C=C, size=size, K=Ks, ray=ray[:, :, :, 64:-64].astype(np.float32), cond=cond.astype(np.float32))

    def features(self, x):
        out = []
        for i in range(0, len(x), self.batch):
            out.append(self.backbone.run(None, {'image': x[i:i + self.batch].astype(np.float16 if self.half else np.float32)})[0])
        return np.concatenate(out).astype(np.float32)

    # -- decoder -----------------------------------------------------------------------------------------------
    def _pose(self, kind, tokens, b):
        raw, cam = self.g[kind]['head'].run(None, {'pose_token': tokens[:, 0]})
        raw, cam = raw.astype(float), cam.astype(float)
        a1, a2 = raw[:, :3], raw[:, 3:6]
        r1 = normalize(a1); r2 = normalize(a2 - np.sum(r1 * a2, -1, keepdims=True) * r1)
        R = np.stack([r1, r2, np.cross(r1, r2)], -1)
        out = dict(raw=raw, cam=cam, g_rot=mat_to_euler('ZYX', R))
        body = decode_body(raw[:, 6:266]); body[:, HAND_PARAMS] = 0; body[:, -3:] = 0
        out.update(body=body, shape=raw[:, 266:311], scale=raw[:, 311:339], hand=raw[:, 339:447])
        out.update(self.mhr.forward(out['g_rot'], body, out['hand'], out['scale'], out['shape'], hand_model=kind == 'hand'))
        self._project(out, b, 10.0 if kind == 'hand' else 1.0)
        return out

    def _project(self, o, b, factor):
        f, cx, cy = b['K'][:, 0, 0], b['K'][:, 0, 2], b['K'][:, 1, 2]
        s, tx, ty = -o['cam'][:, 0], o['cam'][:, 1], -o['cam'][:, 2]
        bs = b['size'] * s * factor + 1e-8
        o['cam_t'] = np.stack([tx + 2 * (b['C'][:, 0] - cx) / bs, ty + 2 * (b['C'][:, 1] - cy) / bs, 2 * f / bs], -1)
        self.reproject(o, b)

    def reproject(self, o, b):
        p = o['kp3d'] + o['cam_t'][:, None]
        o['depth'] = p[..., 2]
        z = np.where(np.abs(p[..., 2:]) < 1e-6, 1e-6, p[..., 2:])
        uv = p[..., :2] / z * b['K'][:, 0, 0][:, None, None] + b['K'][:, :2, 2][:, None]
        o['kp2d'] = uv
        o['kp2d_crop'] = self.to_crop(uv, b)

    @staticmethod
    def to_crop(uv, b):
        return (np.einsum('bij,bkj->bki', b['A'][:, :, :2], uv) + b['A'][:, None, :, 2]) / S - 0.5

    def decode(self, kind, feat, b, prompt=None, prev=None):
        n = len(feat)
        g = self.g[kind]
        pts = np.zeros((n, 1, 2), np.float32) if prompt is None else prompt[0].astype(np.float32)
        lab = np.full((n, 1), -2, np.int64) if prompt is None else prompt[1].astype(np.int64)
        prev_e = np.zeros((n, 522), np.float32) if prev is None else prev.astype(np.float32)
        tok, imf, tpe, ipe = g['init'].run(['tokens', 'image_features', 'token_pe', 'image_pe'], dict(
            features=feat, condition_info=b['cond'], ray_cond=b['ray'], prompt_points=pts, prompt_labels=lab, prev_estimate=prev_e,
            use_initial_estimate=np.full(n, 1 if prev is None else 0, np.int64)))
        it = imf.reshape(n, 1280, -1).transpose(0, 2, 1)
        ip = np.broadcast_to(ipe, imf.shape).reshape(n, 1280, -1).transpose(0, 2, 1)
        for i in range(6):
            tok = g['layers'][i].run(None, {'tokens': tok, 'image_tokens': it, 'token_pe': tpe, 'image_pe': ip})[0]
            nt = g['norm'].run(None, {'tokens': tok})[0]
            pose = self._pose(kind, nt, b)
            if i < 5:
                tok, tpe = g['upd'].run(['updated_tokens', 'updated_token_pe'], {
                    'tokens': tok, 'token_pe': tpe, 'image_features': imf, 'keypoints_2d_crop': pose['kp2d_crop'].astype(np.float32),
                    'keypoint_depth': pose['depth'].astype(np.float32), 'keypoints_3d': pose['kp3d'].astype(np.float32)})
        k = 2 + pts.shape[1]
        pose['hand_tokens'] = nt[:, k:k + 2]
        return pose

    # -- full pipeline -----------------------------------------------------------------------------------------
    def infer(self, imgs, boxes, Ks, hands=True, hand_boxes=None, visible=None):
        """imgs: RGB uint8 list; boxes: xyxy; Ks: (B,3,3). visible (B,2): hands worth a look, the others keep the pose of the body network. Returns dict of batched arrays."""
        Ks = np.asarray(Ks, float)
        b = self.prepare(imgs, boxes, Ks, 1.25)
        feat = self.features(b['x'])
        o = self.decode('body', feat, b)
        n = len(imgs)
        o['hand_ok'] = np.zeros((n, 2), bool)
        if not hands:
            return o
        hb, _ = self.boxhead.run(['hand_boxes', 'hand_logits'], {'hand_tokens': o['hand_tokens']})
        hb = hb.astype(float) * S
        k = b['A'][:, 0, 0]
        ctr = (hb[..., :2] - b['A'][:, None, :, 2]) / k[:, None, None]
        half = hb[..., 2:].max(-1) / k[:, None] / 2
        box = np.concatenate([ctr - half[..., None], ctr + half[..., None]], -1)       # B,2(L,R),4
        if hand_boxes is not None:
            good = np.isfinite(hand_boxes).all(-1)
            box = np.where(good[..., None], hand_boxes, box)
        W = np.array([im.shape[1] for im in imgs], float)
        lb = box[:, 0].copy(); lb[:, [0, 2]] = (W[:, None] - box[:, 0][:, [2, 0]] - 1)
        Kl = Ks.copy()
        L = self.prepare([np.ascontiguousarray(im[:, ::-1]) for im in imgs], lb, Kl, 0.9)
        Rb = self.prepare(imgs, box[:, 1], Ks, 0.9)
        look = np.stack([L['size'], Rb['size']], 1) > 64                 # smaller hands would be rejected below in any case
        if visible is not None:
            look &= visible
        x = np.concatenate([L['x'], Rb['x']]); go = look.T.ravel()        # each look costs as much as the whole body
        fh = np.zeros((2 * n,) + feat.shape[1:], np.float32)
        if go.any():
            fh[go] = self.features(x[go])
        lo, ro = self.decode('hand', fh[:n], L), self.decode('hand', fh[n:], Rb)
        m = self.mhr
        lo['scale'][:, 9] = (m.scale_mean[8] + m.scale_comps[8, 8] * lo['scale'][:, 8] - m.scale_mean[9]) / m.scale_comps[9, 9]
        lw = lo['rots'][:, 42].copy(); lw[:, 1:, :] *= -1
        lhand = lo['hand'][:, 54:].copy()
        rw = ro['rots'][:, 42]
        wrist_g = np.stack([lw, rw], 1)

        def local_wrist(rots):
            zero = rots[:, [76, 40]] @ m.joint_rotation[[77, 41]]
            return np.einsum('kabd,kabc->kadc', zero, wrist_g)       # Z^T G
        ori = euler_to_mat('XZY', o['body'][:, WRIST_IDX].reshape(n, 2, 3))
        diff = _angle(ori, local_wrist(o['rots']))
        l2d = lo['kp2d'][:, 41].copy(); l2d[:, 0] = W - l2d[:, 0] - 1
        r2d = ro['kp2d'][:, 41]
        inside = np.stack([np.abs(lo['kp2d_crop']).max((1, 2)) < 0.5, np.abs(ro['kp2d_crop']).max((1, 2)) < 0.5], 1)
        # crop keypoints of non-hand joints are at the wrist frame origin, so they never leave the box spuriously
        dist = np.stack([np.linalg.norm(l2d - o['kp2d'][:, 62], axis=-1) / L['size'], np.linalg.norm(r2d - o['kp2d'][:, 41], axis=-1) / Rb['size']], 1)
        ok = (diff < 1.4) & look & inside & (dist < 0.25)

        # refine the body with the precise wrist positions as prompts
        pr = np.stack([r2d, l2d, o['kp2d'][:, 8], o['kp2d'][:, 7]], 1)
        pc = self.to_crop(pr, b)
        valid = (np.abs(pc) < 0.5).all(-1) & ok[:, [1, 0, 1, 0]]
        if valid.any():
            lab = np.where(valid, np.array([[41, 62, 8, 7]]), -2)
            pts = np.where(valid[..., None], np.clip(pc + 0.5, 0, 1), 0.0)
            prev = np.concatenate([o['raw'][:, :266], o['shape'], o['scale'], o['hand'], np.zeros((n, 72)), o['cam']], 1)
            o2 = self.decode('body', feat, b, (pts, lab), prev)
            for key in o2:
                if key in o and isinstance(o2[key], np.ndarray) and key != 'hand_tokens':
                    use = valid.any(1)
                    o[key] = np.where(use.reshape((-1,) + (1,) * (o2[key].ndim - 1)), o2[key], o[key])
        new_hand = np.concatenate([lhand, ro['hand'][:, 54:]], 1)
        sc = o['scale'].copy(); sc[:, 9] = lo['scale'][:, 9]; sc[:, 8] = ro['scale'][:, 8]
        sc[:, 18:] = (lo['scale'][:, 18:] + ro['scale'][:, 18:]) / 2
        sh = o['shape'].copy(); sh[:, 40:] = (lo['shape'][:, 40:] + ro['shape'][:, 40:]) / 2
        fk = m.forward(o['g_rot'], o['body'], new_hand, sc, sh, keypoints=False)
        fused = local_wrist(fk['rots'])
        ok = ok & (_angle(ori, fused) < 1.4)
        w = _fix_wrist(mat_to_euler('XZY', fused))
        body = o['body'].copy()
        body[:, WRIST_IDX] = np.where(ok[..., None], w, body[:, WRIST_IDX].reshape(n, 2, 3)).reshape(n, 6)
        hand = np.where(np.repeat(ok, 54, 1), new_hand, o['hand'])
        scale = o['scale'].copy()
        scale[:, 9] = np.where(ok[:, 0], sc[:, 9], scale[:, 9]); scale[:, 8] = np.where(ok[:, 1], sc[:, 8], scale[:, 8])
        cnt = ok.sum(1, keepdims=True)
        mix = lambda a, c: np.where(cnt > 0, (a * ok[:, :1] + c * ok[:, 1:]) / np.maximum(cnt, 1), 0)
        scale[:, 18:] = np.where(cnt > 0, mix(lo['scale'][:, 18:], ro['scale'][:, 18:]), scale[:, 18:])
        shape = o['shape'].copy()
        shape[:, 40:] = np.where(cnt > 0, mix(lo['shape'][:, 40:], ro['shape'][:, 40:]), shape[:, 40:])
        o.update(body=body, hand=hand, scale=scale, shape=shape)
        o.update(m.forward(o['g_rot'], body, hand, scale, shape))
        self.reproject(o, b)
        o['hand_ok'] = ok
        o['hand_box'] = box
        lh2 = lo['kp2d'][:, 21:42].copy(); lh2[..., 0] = W[:, None] - lh2[..., 0] - 1
        o['hand2d'] = np.stack([lh2, ro['kp2d'][:, 21:42]], 1)                        # precise crop reprojection, L,R
        return o


def _angle(A, B):
    t = np.einsum('...ij,...ij->...', A, B)
    return np.arccos(np.clip((t - 1) / 2, -1, 1))


def _fix_wrist(w):
    lim = [(-2.2, 1.0), (-2.2, 1.5), (-1.2, 1.5)]
    wrap = lambda a: np.arctan2(np.sin(a), np.cos(a))
    alt = np.stack([wrap(w[..., 0] + np.pi), wrap(-(w[..., 1] + np.pi)), wrap(w[..., 2] + np.pi)], -1)
    viol = lambda v: sum(np.maximum(l - v[..., i], 0) ** 2 + np.maximum(v[..., i] - h, 0) ** 2 for i, (l, h) in enumerate(lim))
    return np.where((viol(alt) < viol(w))[..., None], alt, w)
