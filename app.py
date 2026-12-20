import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Pindah Kerja', layout='wide')

st.markdown("""
<style>
[data-testid="stHeader"] {display: none;}
.block-container {padding-top: 0;}
.navbar {position: sticky; top: 0; z-index: 999; display: flex; align-items: center;
         justify-content: space-between; padding: 0.9rem 1.5rem; margin-bottom: 1.5rem;
         background: #1F3B57; border-radius: 0 0 10px 10px;}
.navbar .brand {color: white; font-weight: 700; font-size: 1.15rem;}
.navbar a {color: #D6E2EE; text-decoration: none; margin-left: 1.5rem; font-size: 0.95rem;}
.navbar a:hover {color: white;}
</style>
<div class="navbar">
  <span class="brand">Prediksi Pindah Kerja</span>
  <span><a href="#input">Input</a><a href="#hasil">Hasil Prediksi</a></span>
</div>
""", unsafe_allow_html=True)

DESKRIPSI_FITUR = {
    'kode_kota': 'Kode kota tempat tinggal peserta.',
    'jenis_kelamin': 'Jenis kelamin peserta.',
    'pendidikan': 'Jenjang pendidikan terakhir peserta.',
    'jurusan': 'Bidang jurusan pendidikan peserta.',
    'ukuran_perusahaan': 'Jumlah karyawan di perusahaan tempat peserta bekerja saat ini.',
    'jeda_pindah_kerja_thn': 'Selisih tahun antara pekerjaan sebelumnya dan pekerjaan sekarang.',
    'skor_kepuasan_kerja': 'Skor kepuasan peserta terhadap pekerjaannya (30–90).',
    'persentase_kenaikan_gaji': 'Persentase kenaikan gaji terakhir yang diterima peserta.',
    'akses_lamaran_linkedin': 'Seberapa sering peserta membuka lowongan kerja di LinkedIn.',
}
LABEL_JEDA = {0: 'Belum pernah pindah', 1: '1 tahun', 2: '2 tahun', 3: '3 tahun', 4: '4 tahun',
              5: 'Lebih dari 4 tahun'}
URUTAN_PENDIDIKAN = ['sd', 'sma', 's1', 's2', 's3']
LABEL_KELAS = {0: 'Tidak pindah', 1: 'Ingin pindah'}
TIDAK_DIISI = 'Tidak diisi'


@st.cache_resource
def muat_model():
    return joblib.load('model_tuning.pkl')


@st.cache_data
def muat_info():
    with open('info_fitur.json') as f:
        return json.load(f)


def label_fitur(kol):
    return kol.replace('_', ' ').replace('thn', '(tahun)').capitalize()


def urut_ukuran(nilai):
    return -1 if nilai.startswith('<') else int(nilai.split('-')[0].rstrip('+'))


models = muat_model()
info = muat_info()
kategori = info['fitur_kategori']
numerik = info['fitur_numerik']

st.title('Prediksi Keinginan Pindah Kerja Peserta Pelatihan')
st.write(f'Masukkan data peserta, lalu satu klik **Prediksi** akan menjalankan {len(models)} '
         f"model hasil hyperparameter tuning ({', '.join(models)}) dan membandingkan "
         f'hasilnya.')

st.header('Input Data Peserta', anchor='input')
with st.form('form_prediksi'):
    kiri, kanan = st.columns(2)
    with kiri:
        kode_kota = st.selectbox(label_fitur('kode_kota'), kategori['kode_kota'],
                                 format_func=str.upper, help=DESKRIPSI_FITUR['kode_kota'])
        kelamin = st.selectbox(label_fitur('jenis_kelamin'),
                               kategori['jenis_kelamin'] + [TIDAK_DIISI],
                               format_func=lambda x: x if x == TIDAK_DIISI else x.capitalize(),
                               help=DESKRIPSI_FITUR['jenis_kelamin'])
        pendidikan = st.selectbox(label_fitur('pendidikan'),
                                  sorted(kategori['pendidikan'], key=URUTAN_PENDIDIKAN.index)
                                  + [TIDAK_DIISI],
                                  format_func=lambda x: x if x == TIDAK_DIISI else x.upper(),
                                  help=DESKRIPSI_FITUR['pendidikan'])
        jurusan = st.selectbox(label_fitur('jurusan'), kategori['jurusan'] + [TIDAK_DIISI],
                               format_func=lambda x: x if x == TIDAK_DIISI else x.title(),
                               help=DESKRIPSI_FITUR['jurusan'])
        akses = st.selectbox(label_fitur('akses_lamaran_linkedin'),
                             kategori['akses_lamaran_linkedin'] + [TIDAK_DIISI],
                             format_func=lambda x: x if x == TIDAK_DIISI else x.capitalize(),
                             help=DESKRIPSI_FITUR['akses_lamaran_linkedin'])
    with kanan:
        jeda = st.selectbox(label_fitur('jeda_pindah_kerja_thn'), list(LABEL_JEDA),
                            index=int(numerik['jeda_pindah_kerja_thn']['median']),
                            format_func=LABEL_JEDA.get,
                            help=DESKRIPSI_FITUR['jeda_pindah_kerja_thn'])
        ukuran = st.selectbox(label_fitur('ukuran_perusahaan') + ' (karyawan)',
                              sorted(kategori['ukuran_perusahaan'], key=urut_ukuran)
                              + [TIDAK_DIISI],
                              help=DESKRIPSI_FITUR['ukuran_perusahaan'])
        skor_kepuasan = numerik['skor_kepuasan_kerja']
        kepuasan = st.slider(label_fitur('skor_kepuasan_kerja'), float(skor_kepuasan['min']),
                             float(skor_kepuasan['max']), float(skor_kepuasan['median']),
                             step=0.1, help=DESKRIPSI_FITUR['skor_kepuasan_kerja'])
        gaji = numerik['persentase_kenaikan_gaji']
        kenaikan = st.slider(label_fitur('persentase_kenaikan_gaji') + ' (%)',
                             float(gaji['min']), float(gaji['max']), float(gaji['median']),
                             step=0.01, help=DESKRIPSI_FITUR['persentase_kenaikan_gaji'])
    kirim = st.form_submit_button('Prediksi', type='primary', width='stretch')

if kirim:
    st.session_state['input'] = pd.DataFrame([{
        'kode_kota': kode_kota, 'jenis_kelamin': kelamin, 'pendidikan': pendidikan,
        'jurusan': jurusan, 'ukuran_perusahaan': ukuran,
        'jeda_pindah_kerja_thn': float(jeda), 'skor_kepuasan_kerja': kepuasan,
        'persentase_kenaikan_gaji': kenaikan, 'akses_lamaran_linkedin': akses,
    }]).replace(TIDAK_DIISI, np.nan)[info['urutan_fitur']]

st.header('Hasil Prediksi', anchor='hasil')
if 'input' not in st.session_state:
    st.info('Isi data peserta di atas, lalu tekan tombol **Prediksi**.')
    st.stop()

data = st.session_state['input']
prediksi = pd.DataFrame([
    {'Model': nama, 'Probabilitas pindah': float(model.predict_proba(data)[0, 1]),
     'Threshold': float(model.best_threshold_), 'Prediksi': int(model.predict(data)[0])}
    for nama, model in models.items()])

for kolom, (_, baris) in zip(st.columns(len(prediksi)), prediksi.iterrows()):
    with kolom, st.container(border=True):
        st.markdown(f"#### {baris['Model']}")
        if baris['Prediksi'] == 1:
            st.error(f"**{LABEL_KELAS[1]}**")
        else:
            st.success(f"**{LABEL_KELAS[0]}**")
        prob, batas = baris['Probabilitas pindah'], baris['Threshold']
        st.metric('Probabilitas ingin pindah', f"{prob:.1%}")
        st.progress(prob)
        posisi = 'di atas' if prob >= batas else 'di bawah'
        st.caption(f"Batas keputusan model ini {batas:.1%}. Probabilitas {prob:.1%} {posisi} "
                   f"batas, jadi hasilnya **{LABEL_KELAS[int(baris['Prediksi'])].lower()}**.")

mayoritas = int(prediksi['Prediksi'].sum() * 2 > len(prediksi))
sepakat = prediksi[prediksi['Prediksi'] == mayoritas]['Model'].tolist()
beda = prediksi[prediksi['Prediksi'] != mayoritas]['Model'].tolist()
kesimpulan = [
    f"{len(sepakat)} dari {len(prediksi)} model memprediksi peserta ini "
    f"**{LABEL_KELAS[mayoritas].lower()}**"
    + (f"; berbeda: {', '.join(beda)}." if beda else '.'),
    f"Rentang probabilitas antar model: {prediksi['Probabilitas pindah'].min():.1%} – "
    f"{prediksi['Probabilitas pindah'].max():.1%}.",
]
st.markdown('\n'.join(f'- {k}' for k in kesimpulan))
