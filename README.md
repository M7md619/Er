# AI Trainer Studio (Android + PyTorch/ONNX Training Pipeline)

مشروع متكامل يجمع بين:
1. **تطبيق أندرويد (Kotlin)** لاستيراد الصور أو مجلدات الداتا سيت أو الفيديوهات القصيرة والطويلة (مع تقطيع الفيديو إلى مقاطع 5/10 ثوانٍ واستخراج اللقطات الواضحة فقط) وتصدير ملف `dataset.zip` القياسي.
2. **محرك تدريب احترافي (`training/train_pipeline.py`)** يأخذ `dataset.zip` ويدرّبه وفق أقوى الممارسات العالمية وينتج **`best.pt`** و **`best.onnx`**.
3. **GitHub Actions** لبناء ملف `app-debug.apk` تلقائياً بمجرد رفع الملفات إلى المستودع.

## طريقة بناء الـ APK
1. فك ضغط الملف `AITrainerStudio-GitHub.zip`.
2. ارفع جميع الملفات والمجلدات (بما فيها `.github/workflows/build.yml`) إلى مستودع GitHub.
3. ادخل إلى تبويب **Actions** وحمّل `AITrainerStudio-debug-apk`.

## طريقة تدريب النموذج وإنتاج `.pt` و `.onnx`
```bash
pip install -r training/requirements.txt
python training/train_pipeline.py --zip dataset.zip --epochs 100
```
ستجد الملفات النهائية داخل:
`runs/train/custom_model/weights/best.pt`
`runs/train/custom_model/weights/best.onnx`
