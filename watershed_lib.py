import os
import time

import cv2
import numpy as np


def watershed_segmentation(image_path=None):
    if image_path is None:
        base_dir = os.path.abspath(os.path.dirname(__file__))
        image_path = os.path.join(base_dir, 'image.png')

    start_time = time.time()

    # Baca citra warna asli
    original = cv2.imread(image_path)
    if original is None:
        raise FileNotFoundError(f"Citra '{image_path}' tidak ditemukan!")

    # Konversi ke grayscale dan blur untuk mengurangi noise
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Ambil segmentasi awal untuk marker: ambang Otsu terbalik jika objek gelap di latar belakang terang
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Bersihkan noise dan hubungkan area menggunakan operasi morfologi
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # Tentukan sure background dengan dilasi
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # Tentukan sure foreground dengan distance transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # Tentukan area tidak pasti dengan mengurangi fg dari bg
    unknown = cv2.subtract(sure_bg, sure_fg)

    # Marker untuk watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    # Terapkan watershed pada citra warna asli
    markers = cv2.watershed(original, markers)

    # Garis tepi watershed diberi warna merah pada citra asli
    overlay = original.copy()
    overlay[markers == -1] = [0, 0, 255]


    # Hasil segmentasi biner akhir berdasarkan marker foreground
    segmented = np.zeros_like(gray)
    segmented[markers > 1] = 255

    # --- PERBAIKAN: Perhitungan Objek dengan Kontur agar adil dengan Otsu ---
    contours, _ = cv2.findContours(segmented, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    jumlah_objek = 0
    img_color = original.copy() # Gunakan salinan gambar asli untuk menandai objek
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 100: # Batasan area yang sama dengan Otsu
            jumlah_objek += 1
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(img_color, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # Simpan hasil citra
    output_dir = os.path.abspath(os.path.dirname(__file__))
    cv2.imwrite(os.path.join(output_dir, 'hasil_watershed_biner.png'), segmented)
    cv2.imwrite(os.path.join(output_dir, 'hasil_watershed_overlay.png'), overlay)
    cv2.imwrite(os.path.join(output_dir, 'hasil_deteksi_objek_watershed.png'), img_color)

    end_time = time.time()
    elapsed = end_time - start_time

    print('=== HASIL SEGMENTASI WATERSHED ===')
    print(f'Input          : {image_path}')
    print(f'Jumlah objek   : {jumlah_objek} biji kopi') # Metrik sudah setara sekarang
    print(f'Waktu proses   : {elapsed:.4f} detik')

    return {
        'image_path': image_path,
        'biner': os.path.join(output_dir, 'hasil_watershed_biner.png'),
        'overlay': os.path.join(output_dir, 'hasil_watershed_overlay.png'),
        'markers': os.path.join(output_dir, 'hasil_watershed_markers.png'),
        'time': elapsed,
    }


if __name__ == '__main__':
    watershed_segmentation()
