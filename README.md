# Fashion Recommender

A content-based fashion product recommender. Pick a product (or upload your own photo) and the app shows the 5 most similar products.

**Live demo:** https://fashion-recommender-kazim-sutoglu.streamlit.app/

## How it works

1. A pre-trained **ResNet50** (ImageNet weights, no top layer) turns every product image into a 2048-number feature vector.
2. **NearestNeighbors** (euclidean distance) finds the closest vectors to the selected image.
3. A **Streamlit** app shows the results.

## Dataset

This repo only includes the first 5,000 images, to keep it small. The full dataset (about 44,000 product images) can be downloaded from Kaggle:

https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

To use all of it, put the `images` folder next to the notebook, remove the `filenames=filenames[0:5000]` line and run the notebook again.

## Files

| File | What it is |
|---|---|
| `FashionRecommenderModel.ipynb` | Feature extraction and the similarity search, step by step |
| `app.py` | Streamlit app |
| `Images_features.pkl` | Feature vectors of the 5,000 images |
| `filenames.pkl` | Image paths in the same order |
| `images/` | The 5,000 product images |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```
