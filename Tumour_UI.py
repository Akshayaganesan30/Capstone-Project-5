import streamlit as st
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import json
import plotly.express as px
import seaborn as sns

#To Set the background image of the UI
page_bg_img = '''
    <style>
    .stApp {
    background-image: url("https://media0.giphy.com/media/v1.Y2lkPTc5MGI3NjExZHVrdDNzZ3JyMXNtaW5iaG9tYnF1bGFvdmc4bm9mdXYwZWJxY2o0aCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/S3azrhWupBm61PszDr/giphy.gif");
    background-size: cover;
    }
    </style>
    '''
st.markdown(page_bg_img, unsafe_allow_html=True)

# load the saved model and put it in eval mode
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
model = models.efficientnet_b0(weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier = torch.nn.Linear(model.classifier[1].in_features, 4)
model.load_state_dict(torch.load('brain_tumour_eff.pth', map_location='cpu'))
model.eval()

#Define the classes
tumour_type = ["No Tumour","Glioma","Meningioma","Pituitary"]

#Define the tranformer
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0,0,0), (1,1,1))
])
#To display the title of the project
st.title(":blue[Brain Tumor MRI Image Classification]")

st.subheader("Upload an image to predict the Brain Tumour Type")
uploaded_file = st.file_uploader("Choose a file",type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    #st.image(image, caption='Uploaded Image', use_column_width=True)
    # Preprocess the image
    input_image = transform(image).unsqueeze(0)
    # Make prediction
    with torch.no_grad():
        outputs = model(input_image)
        probabilities = F.softmax(outputs, dim=1).cpu().numpy()[0]
    st.subheader("Predictions:")
    for i in range(len(tumour_type)):
        st.write(f"{tumour_type[i]}: {probabilities[i]*100:.2f}%")
    # Plot bar chart
    fig = px.bar(x=probabilities, y=tumour_type, orientation='h', title='Title')
    fig.update_layout(title='Predictions', template='plotly_dark')
    fig.update_xaxes(title_text="Confidence Level")
    fig.update_yaxes(title_text="Tumour Type")
    st.plotly_chart(fig)