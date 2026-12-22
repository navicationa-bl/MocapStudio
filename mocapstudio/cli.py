"""Command line: python -m mocapstudio yakala video.mp4 [video2.mp4 ...] -o klasor --hedef unity"""
import argparse
import os
import sys


def main(argv=None):
    a = argparse.ArgumentParser(prog='mocapstudio', description='Videodan gövde, parmak, yüz ve göz hareketi yakalama'); s = a.add_subparsers(dest='cmd', required=True)
    d = s.add_parser('indir', help='yapay zekâ modellerini indir'); d.add_argument('--modeller')
    y = s.add_parser('yakala', help='videodan animasyon üret'); y.add_argument('video', nargs='+', help='aynı anı çeken bir ya da daha çok video'); y.add_argument('-o', '--cikti', default='cikti')
    y.add_argument('--ad'); y.add_argument('--hedef', default='unity', choices=['blender', 'unity', 'unreal', 'mixamo']); y.add_argument('--bicim', default='fbx', help='virgülle: fbx,glb,bvh,csv')
    y.add_argument('--kalite', default='dengeli', choices=['en_yuksek', 'dengeli', 'hizli']); y.add_argument('--boy', type=float, help='kişinin boyu (cm)'); y.add_argument('--lens35', type=float, help='35 mm eşdeğer odak uzaklığı')
    y.add_argument('--fps', type=float); y.add_argument('--kisi', default='1', help='kişi sırası; çok kamerada her kamera için virgülle, ör. 1,2'); y.add_argument('--yerinde', action='store_true'); y.add_argument('--aygit', default='auto', choices=['auto', 'cpu', 'cuda', 'directml', 'coreml']); y.add_argument('--notr', type=int); y.add_argument('--bakis', type=int)
    y.add_argument('--modeller'); y.add_argument('--proje', help='.mocapstudio proje dosyası olarak da kaydet')
    n = a.parse_args(argv)
    from .engine import models as M
    folder = n.modeller or M.default_dir()

    def bar(f, t):
        sys.stdout.write(f'\r{t[:70]:70s} %{100 * f:5.1f}'); sys.stdout.flush()
    if M.missing(folder):
        if n.cmd == 'yakala':
            print('Modeller eksik. Önce "indir" komutunu çalıştırın.'); return 2
        print('SAM 3D Body modeli Meta SAM License ile gelir (askeri ve silah amaçlı kullanım yasaktır).'); M.download(folder, lambda x, t, m: bar(x / t, m)); print()
    if n.cmd == 'indir':
        print('Modeller hazır:', folder); return 0
    from .engine.detect import Analyzer
    from .engine.pipeline import Take, export
    k = [int(x) - 1 for x in str(n.kisi).split(',')]
    if min(k) < 0 or len(k) not in (1, len(n.video)):
        print('--kisi: tek sayı ya da her kamera için virgülle ayrılmış bir sayı verin (1\'den başlar).'); return 2
    t = Take(folder, n.video, dict(quality=n.kalite, eq35=n.lens35, person=k[0], persons=k if len(k) > 1 else None), dict(height=n.boy / 100 if n.boy else None, neutral=n.notr, look=n.bakis)).open()
    an = Analyzer(folder, n.aygit)
    try:
        t.find_people(an, lambda f, e: bar(f, 'Kişiler aranıyor'))
        p, ok = t.persons()
        if len(p) > 1 and max(len(x['tracks']) for x in t.people) > 1:
            print('\nKişi eşlemesi: ' + ', '.join(f'kamera {i + 1} → ' + ('bulunamadı' if x < 0 else f'{x + 1}{"" if o else " (emin değil, --kisi ile seçin)"}') for i, (x, o) in enumerate(zip(p, ok))))
        t.detect(an, None, lambda f, e: bar(f, f'Yakalanıyor (kalan {e:.0f} sn)'))
    finally:
        an.close()
    m = t.solve(lambda f, s: bar(f, s)); print()
    nm = n.ad or os.path.splitext(os.path.basename(n.video[0].rstrip('/\\')))[0]
    for p in export(m, n.cikti, nm, n.hedef, n.bicim.split(','), n.fps, in_place=n.yerinde):
        print('Yazıldı:', p)
    if n.proje:
        t.save(n.proje)
    print('Ortalama güven:', ', '.join(f'{k} %{100 * float(v.mean()):.0f}' for k, v in m.conf.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
