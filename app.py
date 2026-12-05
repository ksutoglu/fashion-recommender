import streamlit as st
import numpy as np
import pickle as pkl
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50,preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPool2D
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm


Image_features=pkl.load(open('Images_features.pkl','rb'))
filenames=pkl.load(open('filenames.pkl','rb'))

@st.cache_resource # model her tıklamada tekrar yüklenmesin diye
def load_model():
    model=ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))
    model.trainable=False
    return tf.keras.models.Sequential([model,GlobalMaxPool2D()])

model=load_model()

neighbors=NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
neighbors.fit(Image_features)

def extract_features_from_images(image_path, model):
    img=image.load_img(image_path, target_size=(224,224))
    img_array=image.img_to_array(img)
    img_expand_dim=np.expand_dims(img_array, axis=0)
    img_preprocess=preprocess_input(img_expand_dim)
    result=model.predict(img_preprocess, verbose=0).flatten()
    norm_result=result/norm(result)
    return norm_result

st.title('Moda ürün öneri sistemi :dress:')
st.write('Bir ürün seç ya da resim yükle, benzer ürünleri önerelim!')

secim=st.selectbox('Ürün seç',filenames)
file=st.file_uploader('Ya da bir resim yükle',type=['jpg','jpeg','png'])

if file is not None: # resim yuklenmisse onu kullan
    secim=file

st.image(secim, caption='Seçilen ürün', width=200)
input_image=extract_features_from_images(secim, model)
distance,indices=neighbors.kneighbors([input_image])

st.subheader('Benzer ürünler')
col1,col2,col3,col4,col5=st.columns(5) # ilk sonuç ürünün kendisi, o yüzden 1 den başlıyoz
col1.image(filenames[indices[0][1]])
col2.image(filenames[indices[0][2]])
col3.image(filenames[indices[0][3]])
col4.image(filenames[indices[0][4]])
col5.image(filenames[indices[0][5]])
