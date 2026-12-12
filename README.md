# مشروع 21: خريطة تغيّر الغطاء الأرضي بالأقمار الصناعية
**Satellite Land Cover Change Semantic Mapper (Iraq)**

نظام ياخذ صورتين Sentinel-2 لنفس المنطقة بسنتين مختلفة، يصنّف كل بكسل لأربع أصناف
(مباني، غطاء نباتي، ماي، أرض جرداء)، ويطلع خريطة التغيّر ومساحاته بالكم².

## معلومات التسليم

**جامعة بغداد · كلية الهندسة الخوارزمي · قسم هندسة الميكاترونكس · المرحلة الرابعة · Deep Learning**

**أعضاء المجموعة:** أحمد عماد طارق · مريم حيدر سالم · صهيب حسن علي · سرى علي خضير

| | الرابط |
|---|---|
| التقرير التقني (PDF، 32 صفحة) | [report/technical_report.pdf](report/technical_report.pdf) |
| الكود كامل | https://github.com/AhmedITD/landcover-change-iraq |
| الداشبورد أونلاين | https://dashboard-production-76524ca8.up.railway.app |

### الـ Dataset

كل البيانات مفتوحة ومجانية، وتنسحب بـ Google Earth Engine عن طريق `scripts/01_export_gee.py`:

| البيانات | الاستخدام بالمشروع | الرابط |
|---|---|---|
| Sentinel-2 MSI Level-1C (Harmonized) | الصور: 10 bands + NDVI و NDBI و MNDWI، موسم نيسان–حزيران 2018 و 2025 | https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_HARMONIZED |
| Dynamic World V1 | labels التدريب والاختبار (تصويت زمني، اتفاق ≥ 0.7) | https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1 |
| Cloud Score+ S2_HARMONIZED V1 | إزالة الغيوم (`cs_cdf ≥ 0.6`) | https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED |
| ESA WorldCover 10m v200 | مقارنة صنف الأشجار (ليش دمجنا البساتين ويا الغطاء النباتي) | https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v200 |

المنطقة: حزام بغداد `[44.15, 33.10, 44.60, 33.50]`، بدقة 10 م (4217 × 4461 بكسل، ~1881 كم²).
بعد التقطيع: 542 رقعة 256×256 (407 train، 63 val، 72 test) بتقسيم جغرافي.
الملفات الخام (~1.4 GB) ما مرفوعة على GitHub لحجمها، وتتولد من جديد بالسكربت.

> بدينا بستة أصناف، بس Dynamic World على حزام بغداد يصنّف 0.1% بس كأشجار (ESA WorldCover يقول 17%)
> و0% قصب، فالموديل ما راح يتعلمهم. دمجنا الزراعة والأشجار والقصب بصنف "غطاء نباتي".
> لمنطقة الأهوار، نرجّع القصب صنف منفصل من `configs/config.yaml`.

## هيكل المشروع

```
configs/config.yaml        كل الإعدادات: المنطقة، السنوات، الموسم، الأصناف، التدريب
scripts/                   الخطوات بالترتيب (01 ... 08)
src/landcover/
  gee.py                   Earth Engine: صور مركّبة + labels من Dynamic World
  patches.py               التقطيع لـ 256×256 والتقسيم الجغرافي train/val/test
  dataset.py               PyTorch Dataset + augmentation
  models.py                MLP، U-Net من الصفر، U-Net بـ ResNet34 مدرّب مسبقاً
  losses.py                Cross-Entropy + Dice
  metrics.py               confusion matrix، IoU، F1
  engine.py                حلقة التدريب والتقييم
  predict.py               تصنيف المشهد كامل بـ tiles متداخلة
  change.py                كشف التغيّر، مصفوفة التحوّل، المساحات
tests/test_pipeline.py     اختبار كامل على بيانات صناعية (ما يحتاج إنترنت)
data/raw/                  ملفات GeoTIFF من Google Drive
data/patches/              الـ patches (تتولد)
data/manual/               نقاط الـ test اليدوية
outputs/<model>/           الموديلات، المقاييس، الخرائط
Course Materials/          محاضرات المادة (ما تنرفع لـ GitHub)
```

## التشغيل

```bash
pip install -r requirements.txt
python tests/test_pipeline.py            # يتأكد إن كلشي يشتغل
```

| الخطوة | الأمر | الناتج |
|---|---|---|
| 1. تنزيل الصور | `python scripts/01_export_gee.py --dry-run` ثم بدون `--dry-run` | ملفات `s2_*.tif` و `dw_*.tif` بـ Google Drive، تنزلوها لـ `data/raw/` |
| 2. التقطيع | `python scripts/02_make_patches.py` | `data/patches/` + `stats.json` + عدد البكسلات لكل صنف |
| 3. Random Forest | `python scripts/03_train_rf.py` | `outputs/random_forest/` |
| 4. التدريب | `python scripts/04_train.py --model unet_resnet34` | `outputs/unet_resnet34/best.pt` |
| 5. التقييم | `python scripts/05_evaluate.py --model unet_resnet34` | mIoU، F1، confusion matrix |
| 6. خرائط الأصناف | `python scripts/06_predict.py --model unet_resnet34` | `class_*.tif` و `conf_*.tif` |
| 7. التغيّر | `python scripts/07_change.py --model unet_resnet34` | `change.tif`، `transition_km2.csv`، `areas.csv` |
| 8. التقييم اليدوي | `python scripts/08_eval_manual.py --model unet_resnet34 --year 2025 --points data/manual/points_2025.csv` | الدقة على النقاط اليدوية |
| 9. المقارنة | `python scripts/09_compare.py` | `outputs/comparison.csv` و `comparison.png` لفصل النتائج |
| الداشبورد | `streamlit run dashboard/app.py` | خريطة التغيّر والمساحات والتصدير |

**قبل الخطوة 1:** سجّلوا Google Cloud project بـ Earth Engine (مجاني لغير التجاري)،
وحطوا اسمه بـ `project.gee_project` بالـ config. أول مرة أضيفوا `--authenticate`.

**على الجهاز:** البيئة `.venv` بيها PyTorch للـ CPU (ما بقت مساحة لنسخة CUDA). شغّلوا الأوامر بـ `.venv\Scripts\python.exe`.

**على Colab** (إذا ماكو GPU): [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)، أو ارفعوا المجلد لـ Drive وبالـ notebook:
```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/Deep-learning-project
!pip install -q -r requirements.txt
!python scripts/04_train.py --model unet_resnet34
```

## ربط المشروع بالمادة

المشروع مبني على نفس الأدوات والأسلوب اللي بالمختبرات (PyTorch، `Dataset`/`DataLoader`،
`nn.Sequential`، `CrossEntropyLoss`، confusion matrix)، وكل موديل يمثل خطوة من المادة:

| من المادة | وين بالمشروع | شنو أضفنا |
|---|---|---|
| Lab 1: Tensors | كل صورة tensor بأبعاد (13, 256, 256) | 13 channel بدل 1 |
| Lab 2-3: Perceptron و MLP | `PixelMLP` بـ `models.py` | MLP بطبقتين مخفيتين يشتغل على كل بكسل (بـ 1×1 conv) |
| Lab 4-5 و Lect 3-4: Gradient descent و Backprop | `engine.py`: نفس الحلقة `zero_grad → loss → backward → step` | AdamW + cosine learning rate |
| Lab 6-7: MNIST MLP + confusion matrix | `metrics.py`: `top_confusions` مثل جدول "شنو الأرقام اللي تتلخبط" | IoU و F1 لكل صنف، لأن الدقة وحدها تضلل وية أصناف غير متوازنة |
| Lect 6-7: CNN | `UNet` من الصفر (conv 3×3، ReLU، max-pool) | decoder + skip connections حتى نطلع تصنيف لكل بكسل مو صنف للصورة |
| ما بالمادة | `unet_resnet34` | encoder مدرّب مسبقاً (transfer learning)، Dice loss، augmentation |
| Lect 8: RNN | امتداد اختياري: `01_export_gee.py --monthly-ndvi` يطلع NDVI شهري | LSTM على السلسلة الزمنية يقسّم "الغطاء النباتي" مرة ثانية لزراعة (خضرة موسمية) وبساتين (خضرة طول السنة)، الشي اللي Dynamic World ما يقدر عليه |

## المقارنات (فصل النتائج)

| # | الموديل | `--model` |
|---|---|---|
| 1 | Random Forest (baseline) | `03_train_rf.py` |
| 2 | MLP لكل بكسل (من المختبر) | `mlp` |
| 3 | U-Net من الصفر | `unet` |
| 4 | U-Net + ResNet34 بدون تدريب مسبق | `unet_resnet34_scratch` |
| 5 | U-Net + ResNet34 مدرّب مسبقاً (الأساسي) | `unet_resnet34` |
| 6 | اختياري: DeepLabV3+ | `deeplabv3plus` |

المقارنة 2 ضد 3 تبيّن قيمة السياق المكاني (الجيران)، و 4 ضد 5 تبيّن قيمة التدريب المسبق.

## النتائج (حزام بغداد، 2018 إلى 2025)

| الموديل | test mIoU | الدقة الكلية | IoU المباني |
|---|---|---|---|
| **U-Net من الصفر** | **0.916** | **0.958** | **0.84** |
| U-Net + ResNet34 (ImageNet) | 0.890 | 0.948 | 0.77 |
| U-Net + ResNet34 (بدون تدريب مسبق) | 0.880 | 0.944 | 0.73 |
| MLP لكل بكسل | 0.681 | 0.807 | 0.29 |
| Random Forest | 0.660 | 0.803 | 0.25 |

- حوالي **100 كم² غطاء نباتي صار مباني** (U-Net 98.8، ResNet34 102.5)، والغطاء النباتي نقص 82 كم² صافي (−14%).
- الأرقام مقارنة ويا labels من Dynamic World، مو ويا الواقع. Dynamic World يصنّف أحياء كثيفة مثل مدينة الصدر "أرض جرداء"، فالحد بين المباني والجرداء ضعيف.
- كل الموديلات تدربت على CPU (15 epoch للعميقة) بسبب مساحة القرص.

## قرارات مهمة

- **Sentinel-2 L1C مو L2A:** الـ L2A ما متوفر عالمياً قبل كانون الأول 2018، فسنة 2018 تطلع فارغة. Dynamic World نفسه مبني على L1C.
- **الغيوم:** Cloud Score+ (`cs_cdf ≥ 0.6`) ثم median لكل موسم.
- **الـ labels:** نجمع احتمالات Dynamic World لكل صنف من أصنافنا (مثلاً غطاء نباتي = crops + grass + trees + flooded_vegetation)، وكل صورة بالموسم "تصوّت" لصنف.
  الـ label هو الصنف اللي أخذ أكثر أصوات، والثقة هي نسبة الصور المتفقة عليه، ونهمل البكسل إذا أقل من 0.7.
  جربنا معدل الاحتمالات أول: بقى بس 17% من البكسلات فوق 0.6، أما بالتصويت فيبقى ~79%.
  `shrub_and_scrub` راح للأرض الجرداء. هذا قرار لازم ينكتب بالتقرير، ويتغير من الـ config.
- **التقسيم الجغرافي:** المنطقة تنقسم لمربعات ~10 كم، وكل مربع كامل يروح لـ train أو val أو test. نفس الموقع بنفس الـ split بالسنتين.
- **التغيّر:** نعدّ البكسل متغيّر بس إذا الثقة بالسنتين ≥ 0.6. هالشي يقلل التغيّرات الوهمية.
- **دقة التغيّر أقل من دقة التصنيف:** إذا كل خريطة دقتها 90%، تقريباً 81% من البكسلات صحيحة بالسنتين. لهذا نحتاج عينة يدوية خاصة بالتغيّر.

## النقاط اليدوية

`data/manual/points_template.csv` يبين الصيغة بس (الإحداثيات بيه أمثلة، مو labels حقيقية).
ارسموا 300 إلى 500 نقطة بـ QGIS على صور عالية الدقة، تغطي كل الأصناف (حتى الماي القليل)،
وصدّروها CSV بأعمدة `lon,lat,class`. هاي تُستخدم للتقييم بس، أبداً مو للتدريب.

## الباقي

- [x] تنزيل البيانات، التدريب، التقييم، كشف التغيّر
- [x] التقرير التقني (`report/`) والداشبورد أونلاين
- [ ] رسم النقاط اليدوية
- [x] الداشبورد (`dashboard/app.py`): مقارنة بـ slider، خريطة بطبقات، جدول المساحات، مصفوفة التحوّل، خريطة الثقة، تصدير GeoTIFF و PDF
- [ ] اختياري: LSTM على NDVI الشهري
