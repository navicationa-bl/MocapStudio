# MocapStudio

Videodan gövde, parmak, yüz, ağız ve göz hareketi yakalayan masaüstü uygulaması. Blender, Unity ve Unreal Engine için FBX, GLB, BVH ve ARKit adlı yüz eğrileri yazar. Dosyalar gerçek Blender'da sınandı; Unity ve Unreal'da içe aktarma denenmedi.

## İndir

**[MocapStudio-Kurulum.exe](https://github.com/navicationa-bl/MocapStudio/releases/latest/download/MocapStudio-Kurulum.exe)** (Windows 10 veya üzeri, 64 bit, 149 MB)

1. Dosyayı indirip çalıştırın. Kurulum imzasız olduğu için Windows "bilinmeyen yayımcı" uyarısı verir: **Ek bilgi › Yine de çalıştır**.
2. İlk kullanımda yaklaşık 2,2 GB yapay zekâ modeli bir kez indirilir. Videolarınız bilgisayarınızdan çıkmaz.
3. Videoyu pencereye sürükleyin, kişinin boyunu girin, **Hareketi yakala** düğmesine basın.

Ayrıntılı anlatım: [KILAVUZ.html](https://github.com/navicationa-bl/MocapStudio/releases/latest/download/KILAVUZ.html) (indirip tarayıcıda açın; programda da **Yardım** menüsündedir).

## Doğruluk

Videodan yüzde 100 kesin hareket çıkarmak mümkün değildir. Geliştirme sırasında ölçülen ortalama hatalar:

| | İyi görüntü | Karanlık, bulanık veya çok düşük çözünürlük |
|---|---|---|
| Gövde, tek kamera | 31–55 mm | 61–71 mm |
| Gövde, 2 kamera | 24–36 mm | ölçülmedi |
| Parmak bükülmesi | 10–14° | 23–30° |
| Bakış yönü | 6–7° | 14–22° |

- Parmak ve bakış ile zor görüntü değerleri yalnızca sanal karakterlerde ölçüldü. Gerçek kişide hata daha büyük olabilir.
- İyi görüntüdeki gövde değerlerinin referansı, programın da kullandığı 2B algılayıcıya dayanır ve ayarlar aynı çekimle yapıldı; gerçek hata daha yüksek olabilir.
- Boy girilmezse ölçek yanlış çıkabilir: bir testte boy girilince hata 80 mm'den 36 mm'ye indi.

**Henüz denenmedi:** gerçek bir Windows bilgisayarı (yalnızca Wine altında çalıştırıldı), ekran kartıyla çalışma, Unity ve Unreal Engine'e aktarma. Ekran kartı olmadan çok yavaştır (4 çekirdekli işlemcide 3B analiz kare başına yaklaşık 15 saniye).

## Kaynaktan çalıştırma

Python 3.12 gerekir.

```
pip install mediapipe numpy scipy onnxruntime-directml opencv-contrib-python pyside6-essentials pyopengl certifi
python -m mocapstudio                                      # arayüz
python -m mocapstudio indir                                # modeller (2,2 GB)
python -m mocapstudio yakala video.mp4 -o cikti --hedef unity --bicim fbx,csv
```

NVIDIA kartı olan Linux bilgisayarlarda `onnxruntime-directml` yerine `onnxruntime-gpu` kurun.

## Klasörler

| Klasör | İçerik |
|---|---|
| `mocapstudio/engine` | algılama, 3B çözücü, el/yüz/göz, çok kamera |
| `mocapstudio/export` | FBX, GLB, BVH, CSV yazıcıları ve önizleme mankeni |
| `mocapstudio/ui` | arayüz |
| `eklentiler` | Blender eklentisi ve Unity betiği |
| `kurulum` | Windows paketinin kaynakları (NSIS) |
| `tests` | testler; `MOCAP_BLENDER_PY` bpy kurulu bir Python'u gösterirse dosyalar gerçek Blender ile karşılaştırılır |
| `LISANSLAR` | üçüncü taraf lisans metinleri |

## Üçüncü taraf lisansları

Kullanılan modeller ve kitaplıkların lisansları `LISANSLAR` klasöründedir. SAM 3D Body modeli Meta "SAM License" ile gelir: ticari kullanım serbesttir; askerî, silah ve ITAR kapsamındaki kullanımlar yasaktır.
