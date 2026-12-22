// MocapStudio – Unity yardımcısı (Unity 2021.3 ve üzeri). Bu dosyayı projenizde Assets/Editor klasörüne koyun.
//  * Adında "mocap" geçen ya da "MocapStudio" klasöründeki FBX dosyalarını otomatik Humanoid olarak ayarlar.
//  * Araçlar > MocapStudio: yüz (blendshape) eğrilerini kendi karakterinizin yüz mesh'ine taşıyan yeni bir klip üretir.
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

public class MocapStudioImport : AssetPostprocessor
{
    void OnPreprocessModel()
    {
        string p = assetPath.ToLowerInvariant();
        if (!p.EndsWith(".fbx") || !(p.Contains("/mocapstudio/") || Path.GetFileName(p).Contains("mocap"))) return;
        var m = (ModelImporter)assetImporter;
        if (!m.importSettingsMissing) return;                     // elle yaptığınız ayarlara dokunma
        m.animationType = ModelImporterAnimationType.Human;
        m.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        m.importBlendShapes = true;
        m.animationCompression = ModelImporterAnimationCompression.Off;
        m.resampleCurves = false;
    }
}

public class MocapStudioFace : EditorWindow
{
    AnimationClip clip; GameObject character; string info = "";

    [MenuItem("Araçlar/MocapStudio/Yüz eğrilerini karakterime taşı")]
    static void Open() { GetWindow<MocapStudioFace>("MocapStudio yüz"); }

    static string Key(string n)
    {
        n = n.Substring(n.LastIndexOf('.') + 1);
        n = Regex.Replace(n, "[ _\\-]", "").ToLowerInvariant();
        return Regex.Replace(Regex.Replace(n, "left$", "l"), "right$", "r");
    }

    void OnGUI()
    {
        clip = (AnimationClip)EditorGUILayout.ObjectField("MocapStudio klibi", clip, typeof(AnimationClip), false);
        character = (GameObject)EditorGUILayout.ObjectField("Karakter (sahnede)", character, typeof(GameObject), true);
        GUI.enabled = clip != null && character != null;
        if (GUILayout.Button("Yeni klip üret")) Build();
        GUI.enabled = true;
        EditorGUILayout.HelpBox(info == "" ? "Karakterin yüz mesh'inde ARKit adlı blendshape'ler (jawOpen, eyeBlinkLeft ...) olmalı. Gövde hareketi Humanoid ile zaten aktarılır." : info, MessageType.Info);
    }

    void Build()
    {
        var outClip = new AnimationClip { frameRate = clip.frameRate, name = clip.name + "_" + character.name };
        EditorUtility.CopySerialized(clip, outClip);
        outClip.name = clip.name + "_" + character.name;
        var source = new Dictionary<string, AnimationCurve>();
        foreach (var b in AnimationUtility.GetCurveBindings(clip).Where(b => b.propertyName.StartsWith("blendShape.")))
        {
            source[Key(b.propertyName)] = AnimationUtility.GetEditorCurve(clip, b);
            AnimationUtility.SetEditorCurve(outClip, b, null);
        }
        int n = 0;
        foreach (var r in character.GetComponentsInChildren<SkinnedMeshRenderer>(true))
        {
            if (r.sharedMesh == null) continue;
            string path = AnimationUtility.CalculateTransformPath(r.transform, character.transform);
            for (int i = 0; i < r.sharedMesh.blendShapeCount; i++)
            {
                string shape = r.sharedMesh.GetBlendShapeName(i);
                AnimationCurve c;
                if (!source.TryGetValue(Key(shape), out c)) continue;
                AnimationUtility.SetEditorCurve(outClip, EditorCurveBinding.FloatCurve(path, typeof(SkinnedMeshRenderer), "blendShape." + shape), c);
                n++;
            }
        }
        if (n == 0) { info = "Eşleşen blendshape bulunamadı. Karakterinizde ARKit adlı yüz şekilleri yok."; return; }
        string file = AssetDatabase.GenerateUniqueAssetPath("Assets/" + outClip.name + ".anim");
        AssetDatabase.CreateAsset(outClip, file);
        AssetDatabase.SaveAssets();
        info = n + " yüz eğrisi taşındı: " + file;
        EditorGUIUtility.PingObject(outClip);
    }
}
