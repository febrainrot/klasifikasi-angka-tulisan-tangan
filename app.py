from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title="Baca Digit", page_icon="🔢")
st.title("Baca Digit")
st.write("Kenali satu angka tulisan tangan dari kisi 8 × 8.")

# Lokasi model dihitung dari folder app.py, bukan dari folder terminal
PATH_MODEL = Path(__file__).resolve().parent / "model.joblib"


@st.cache_resource
def muat_model():
    return joblib.load(PATH_MODEL)


if not PATH_MODEL.exists():
    st.error("model.joblib tidak ditemukan. Letakkan satu folder dengan app.py.")
    st.stop()
try:
    data = muat_model()
except Exception as galat:
    st.error(f"Model gagal dimuat. Pasang versi pustaka sesuai requirements.txt. Rincian: {galat}")
    st.stop()

if data["versi_sklearn"] != sklearn.__version__:
    st.warning(f"Versi scikit-learn berbeda: model {data['versi_sklearn']}, "
               f"aplikasi {sklearn.__version__}.")
st.caption(f"Model {data['nama']}  •  F1 makro uji {data['skor']['f1']:.3f}  •  "
           f"Akurasi uji {data['skor']['accuracy']:.3f}")

# Input: contoh dari data uji atau kisi kosong
pilihan = st.selectbox("Pilih contoh uji atau mulai dari nol",
                       list(range(10)) + ["Kosong"])
awal = (np.zeros((8, 8), dtype=int) if pilihan == "Kosong"
        else data["contoh"][pilihan].reshape(8, 8))
st.write("Ubah nilai piksel. 0 berarti latar gelap dan 16 paling terang.")
aturan = {str(i): st.column_config.NumberColumn(
    min_value=0, max_value=16, step=1, required=True) for i in range(8)}
edit = st.data_editor(pd.DataFrame(awal, columns=list(aturan)),
                      column_config=aturan, hide_index=True,
                      key=f"digit_{pilihan}")
x = edit.to_numpy(dtype=float)
if not np.isfinite(x).all() or x.min() < 0 or x.max() > 16:
    st.error("Isi semua piksel dengan angka 0 sampai 16.")
    st.stop()

# Pratinjau dan prediksi
kiri, kanan = st.columns(2)
gambar = (x * 255 / 16).astype("uint8")
kiri.image(gambar.repeat(24, 0).repeat(24, 1), caption="Pratinjau")
if x.max() == x.min():
    kanan.info("Buat pola angka dahulu.")
else:
    hasil = data["model"].predict(x.reshape(1, 64))[0]
    kanan.metric("Prediksi angka", int(hasil))
    if pilihan != "Kosong" and np.array_equal(x, awal):
        kanan.write(f"Label asli contoh uji = {pilihan}")
    else:
        kanan.write("Pola baru tidak memiliki label pembanding.")
st.caption("Model selalu memilih salah satu digit 0 sampai 9. "
           "Hasil untuk pola acak tidak dapat diandalkan.")
