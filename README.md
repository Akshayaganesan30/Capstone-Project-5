# Capstone-Project-5
Brain Tumor MRI Image Classification


AIM :  To develop a deep learning-based solution for classifying brain MRI images into multiple categories according to tumor type

Business use cases :
      AI-Assisted Medical Diagnosis
      Early Detection and Patient Triage
      Research and Clinical Trials
      Second-Opinion AI Systems


Project Approach :
        Data Preprocessing : Normalizing the pixel values to 0 to 1 range, Converting the image to 224*224 Pixels
        Data Augmentation : To Create new training examples by modifying existing ones. The key idea is to introduce variety in a way that doesn’t change the meaning of the data.
        Model Building :Custom CNN 
        Transfer Learning : Loading Pretrained model and training it with tumour data
        Model Evaluation and comparision : Evaluating the model using Accuracy and Recall and choosing the best model
        Streamlit Deployment

