# Sistem Klasifikasi Citra Penyakit Buah Mangga Menggunakan Transfer Learning VGG16

Website ini memungkinkan Anda mengunggah gambar buah mangga dan memprediksi penyakitnya menggunakan model deep learning VGG16.

## Fitur
- Upload gambar buah mangga
- Prediksi penyakit (Antraknosa, Bercak Daun, Busuk Buah, Sehat)
- Tampilan hasil prediksi dan akurasi

## Cara Menjalankan
1. Pastikan Python sudah terinstall.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Letakkan model VGG16 Anda di folder `model/` dengan nama `vgg16_mangga.h5`.
4. Jalankan aplikasi:
   ```bash
   python app.py
   ```
5. Buka browser ke `http://127.0.0.1:5000`

## Catatan
- Model VGG16 harus sudah dilatih untuk klasifikasi penyakit buah mangga.
- Folder `static/uploads/` digunakan untuk menyimpan gambar yang diupload.

---

**Ganti model dan kelas penyakit sesuai kebutuhan Anda.**
