# Deploy the leaf disease app with Streamlit

## 1. Get the trained model
Step 8 of the Colab notebook downloads `cnn.pth` or `resnet18.pth`. Copy it into this folder
(next to `app.py`). `resnet18.pth` is ~45 MB, which is fine for GitHub (limit 100 MB).

## 2. Try it on your computer (optional)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Deploy free on Streamlit Community Cloud
1. Create a GitHub account and a **new public repository** (e.g. `leaf-disease-app`).
2. Upload these files to the repo root: `app.py`, `requirements.txt`, and your `.pth` model.
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Click **Create app** → pick your repo, branch `main`, main file `app.py` → **Deploy**.
5. After a few minutes you get a public link like `https://your-app.streamlit.app`.

## Tips
- Only one `.pth` file should be in the repo; the app uses the first one it finds.
- If the app can't find a model it shows an upload box, so you can still try it.
- To change the model later, replace the `.pth` file on GitHub; the app redeploys automatically.
