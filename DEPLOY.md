# Deploy HeatSense AI

## Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Choose **Create app** and select your repository/branch.
4. Main file path: `app.py`
5. Deploy.

For the most reliable college demo, include the downloaded IMD `data/raw/IMD_TMAX_YYYY.grd` files in the repo if the total repository size remains acceptable. Otherwise the app can fetch missing annual files at runtime, but first-load speed and host network access can vary.

## Render alternative

Use this start command:

```text
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

## Local run

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```
