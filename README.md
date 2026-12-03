# Dashboard BI Karhutla

## Struktur proyek

```text
data/
  raw/          # Lokasi data sumber mentah (belum disertakan di repository)
  processed/    # Data mart Parquet yang dibaca dashboard
etl/
  build_tab2_marts.py
modelling/      # Disiapkan untuk skrip pelatihan dan evaluasi model
dashboard/
  app.py        # Dashboard Streamlit, terdiri atas lima tab
requirements.txt
```

## Menjalankan dashboard

Dari direktori root proyek:

```powershell
python -m streamlit run dashboard\app.py
```

`app.py` di direktori root juga meneruskan eksekusi ke dashboard. Gunakan
`app.py` sebagai entrypoint deploy lama, atau `dashboard/app.py` jika
entrypoint pada layanan deploy sudah diperbarui.

Dashboard membaca delapan berkas Parquet dari `data/processed/`. Skrip ETL
`etl/build_tab2_marts.py` membentuk mart Tab 2 dari data hotspot bersih dan
mart iklim yang tersedia. Letakkan `clean_hotspots_gambut.parquet` di
`data/raw/`, gunakan salinan lama di folder Downloads, atau berikan lokasi
berkas sebagai argumen:

```powershell
python etl\build_tab2_marts.py "D:\path\to\clean_hotspots_gambut.parquet"
```


