# MocapStudio

Videodan gövde, parmak, yüz, ağız ve göz hareketi yakalayan masaüstü uygulaması. Blender, Unity ve Unreal Engine için FBX, GLB, BVH ve ARKit adlı yüz eğrileri yazar. Dosyalar gerçek Blender'da sınandı; Unity ve Unreal'da içe aktarma denenmedi.

## İndir ve kur

**[ZIP dosyasını indirin](https://github.com/navicationa-bl/MocapStudio/archive/refs/heads/main.zip)** (yaklaşık 150 MB; Windows 10 veya üzeri, 64 bit)

1. İnen ZIP dosyasına sağ tıklayıp **Tümünü ayıkla** deyin.
2. Çıkan klasördeki **`KUR.cmd`** dosyasına çift tıklayın. Kurulum parçalarını birleştirir, dosyayı denetler ve kurulumu başlatır.
3. Windows "bilinmeyen yayımcı" uyarısı verirse **Ek bilgi › Yine de çalıştır** seçin. Kurulum dosyası imzalı değildir.
4. Programı açın, videoyu pencereye sürükleyin, kişinin boyunu girin ve **Hareketi yakala** düğmesine basın. İlk kullanımda yaklaşık 2,2 GB yapay zekâ modeli bir kez indirilir. Videolarınız bilgisayarınızdan çıkmaz.

Program yeni sürümleri kendisi bulur, indirir ve bir sonraki açılışta kurar (**Yardım › Kendiliğinden güncelle** ile kapatılabilir). 1.0 sürümünde bu özellik yoktu; oradan geçerken yukarıdaki adımları bir kez daha uygulayın, modeller yeniden inmez.

Kurulumdan sonra ayıkladığınız klasörü silebilirsiniz. Ayrıntılı anlatım klasördeki `KILAVUZ.html` dosyasındadır; programda da **Yardım** menüsünden açılır.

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

**Henüz denenmedi:** 1.1 sürümü gerçek bir Windows bilgisayarında (yalnızca Wine altında çalıştırıldı), ekran kartıyla çalışma, Unity ve Unreal Engine'e aktarma. Ekran kartı olmadan çok yavaştır (4 çekirdekli işlemcide 3B analiz kare başına yaklaşık 15 saniye); program uzun işlerden önce tahmini süreyi gösterir.

## Sürümler

**1.1.1**
- Ekran kartı ile işlemci ilk kullanımda ölçülür ve hızlı olan kullanılır. Önceki sürümler, işlemciden yavaş olsa bile her zaman ekran kartını seçiyordu.
- Kadrajda görünmeyen el için ayrıca 3B analiz yapılmaz; bir el görünmüyorsa 3B ağın süresi yaklaşık dörtte bir, iki el de görünmüyorsa yarıdan fazla kısalır.

**1.1.0**
- Düzeltildi: 528 kareden uzun her video ölçümden sonra "operands could not be broadcast" hatasıyla duruyordu. 1.0 sürümünde kaydedilmiş, hareketi hesaplanamamış projeler açılınca kendiliğinden tamamlanır.
- Ölçümler ara ara saklanır; durdurulan ya da çöken yakalama kaldığı yerden sürer.
- Uzun ölçümlerden önce her kalite için tahmini süre gösterilir. Kaliteler artık videonun kare hızından bağımsızdır, 60 fps video iki kat uzun sürmez.
- Kendiliğinden güncelleme.
- Aynı anı göstermeyen videolar fark edilir ve birleştirilmez; videolar tek tek çıkarılabilir.
- Küçük ekranlarda sağ panel artık kesilmez.

**1.0.0** İlk sürüm.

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
| `surum.json`, `guncelleme` | kurulu kopyaların baktığı sürüm bilgisi ve güncelleme arşivi (`kurulum/yayinla.py` üretir) |
| `kurulum-parcalari` | hazır kurulum dosyasının parçaları; `KUR.cmd` birleştirir (GitHub tek dosyada en fazla 100 MB kabul ediyor) |
| `tests` | testler; `MOCAP_BLENDER_PY` bpy kurulu bir Python'u gösterirse dosyalar gerçek Blender ile karşılaştırılır |
| `LISANSLAR` | üçüncü taraf lisans metinleri |

## Üçüncü taraf lisansları

Kullanılan modeller ve kitaplıkların lisansları `LISANSLAR` klasöründedir. SAM 3D Body modeli Meta "SAM License" ile gelir: ticari kullanım serbesttir; askerî, silah ve ITAR kapsamındaki kullanımlar yasaktır.
