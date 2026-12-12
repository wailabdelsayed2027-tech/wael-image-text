# مكتب م/ وائل عبدالسيد — فصل النص عن الصورة

برنامج بيشتغل في المتصفح بالكامل (من غير سيرفر ومن غير ما يبعت أي صورة لأي حد):

1. **فصل الكلام عن الورقة**: مطبوع أو بخط الإيد، مع الحفاظ على نسيج الورق وسطور الكراسة والجداول.
2. **قراءة النص وتعديله**: PaddleOCR بيحدد السطور، وTesseract بيقرا العربي، والجدول للتعديل.
3. **وورد**: تصدير ملف Word كل سطر فيه في مربع نص بمكانه، ورجوعه تاني لصورة.
4. **إزالة خلفية** للصور اللي خلفيتها لون واحد.
5. **الختم**: فصل الختم (PNG شفاف)، وتعديل الكلام اللي تحته، ورجوع الختم بنفس شكله.
6. **تحسين الجودة**: Real-ESRGAN ×2 / ×4.

المسح فيه طريقتين: «نسيج الورق» (فوري)، و«ذكاء اصطناعي MI-GAN» (أدق فوق الرسومات).
الصورة بتفضل بمقاسها الأصلي، والحفظ PNG من غير ضغط.

## التشغيل
افتح رابط GitHub Pages. أول مرة محتاج نت عشان ينزّل بايثون (Pyodide) وملف اللغة العربي والموديلات اللي بتستخدمها.

## الملفات
- `index.html` — البرنامج (بايثون جواه).
- `models/` — موديلات ONNX: MI-GAN (مسح)، PP-OCRv6 det (تحديد السطور)، Real-ESRGAN general x4v3 (تحسين).
- `python_core.py` — كود البايثون اللي جوه الصفحة.
- `desktop/` — نسخة الكمبيوتر (Python + Streamlit) للشغل من غير نت.
- `samples/` — صور تجريبية.

## المكتبات والتراخيص
- Pyodide (MPL-2.0) — https://github.com/pyodide/pyodide
- Tesseract.js (Apache-2.0) — https://github.com/naptha/tesseract.js
- ONNX Runtime Web (MIT) — https://github.com/microsoft/onnxruntime
- PaddleOCR PP-OCRv6 det (Apache-2.0) — https://github.com/PaddlePaddle/PaddleOCR — النسخة ONNX من RapidOCR (Apache-2.0)
- MI-GAN (MIT) — https://github.com/Picsart-AI-Research/MI-GAN — الأوزان من IOPaint (https://github.com/Sanster/IOPaint)
- Real-ESRGAN (BSD-3-Clause) — https://github.com/xinntao/Real-ESRGAN
