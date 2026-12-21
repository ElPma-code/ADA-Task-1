# PAA Task 1 

By:
1. Maria Putu Evelyne Corena Puryatma - 5054251011
2. Dinnetza Araafya Yudetti - 5054251018

## Introduction

Anomali adalah data yang berbeda dari pola data normal. Tugas ini meminta kami menentukan apakah setiap data uji termasuk normal atau anomali. Data latih yang tersedia hanya berisi data normal tanpa label, sehingga masalah ini termasuk deteksi anomali unsupervised. Model hanya mempelajari seperti apa data normal. Sebuah data uji dianggap anomali jika letaknya jauh dari semua data normal.
Pendekatan dasar (baseline) yang diberikan di main.py adalah k-nearest neighbour (k-NN). Skor anomali sebuah data uji adalah jaraknya ke data normal terdekat di memory bank. Semakin besar jaraknya, semakin besar kemungkinan data itu anomali. Masalahnya, baseline ini membandingkan setiap data uji dengan seluruh data normal secara berurutan:
1. Jumlah perbandingan jarak: 900.000 × 337.500 ≈ 3,04 × 10¹¹
2. Jumlah operasi (32 fitur per perbandingan): ≈ 9,7 × 10¹²
3. Kompleksitas: O(M · N · d), dengan M = jumlah data uji, N = jumlah data normal, dan d = jumlah fitur
Pada laptop kami dengan satu thread CPU, baseline ini diperkirakan butuh sekitar 3,1 jam untuk seluruh  data uji. Angka ini diekstrapolasi dari 1.000 titik uji acak. Waktu itu terlalu lama untuk penggunaan nyata.
Karena itu, persoalan utama tugas ini adalah mempercepat deteksi anomali tanpa menurunkan kualitas deteksinya secara berarti. Caranya dengan paradigma divide and conquer dan/atau greedy, supaya setiap data uji tidak perlu dibandingkan dengan seluruh memory bank.

## Solution and Comparison
Kami mencoba beberapa algoritma dan 2 algoritma terbaik adalah  PCA Tree dengan Mahalanobis Distance dan Greedy Coroset. Kami bandingkan keduanya dengan baseline dan kemudian kami lihat algoritma mana yang terbaik untuk menjadi solusi akhir dari tugas ini.

| Metode | Total waktu (1 thread CPU) | PR-AUC (setelah smoothing) | F1 TNR 95% (setelah smoothing) | Accuracy (setelah smoothing) |
| :--- | :---: | :---: | :---: | :---: |
| kNN | 3,1 jam | 0,719 | 0,661 | 0,940 |
| Greedy Coreset 1% | 8 detik | 0,736 | 0,671 | 0,942 |
| Tree + Mahalanobis | 0.5 detik | 0,747 | 0,670 | 0,942 |

Kedua solusi berhasil memecahkan masalah utama baseline k-NN, yaitu waktu komputasi, tanpa menurunkan kualitas deteksi. Secara keseluruhan, tree PCA adalah pilihan terbaik karena paling cepat dan kualitas deteksinya setara atau lebih baik dari metode lain.
Ada satu temuan penting bahwa smoothing spasial menaikkan PR-AUC sekitar 0,17–0,22 di semua metode. Kenaikan ini lebih besar daripada selisih antar metode, karena anomali yang sebenarnya berbentuk area, bukan piksel tunggal. Jadi, paradigma divide and conquer dan greedy bisa mengubah deteksi anomali dari hitungan jam menjadi hitungan detik. Pemanfaatan struktur spasial data juga sama pentingnya untuk kualitas deteksi.


