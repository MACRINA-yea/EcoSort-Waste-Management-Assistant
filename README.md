# EcoSort-Waste-Management-Assistant

An integrated AI system for Metro City's waste management department that 
helps residents properly sort and dispose of waste, combining image 
classification, text classification, and retrieval-augmented generation.

## Overview

This project builds three AI components and integrates them into a single 
assistant:

1. **Image Classification (CNN)** — identifies waste material from photos 
   using transfer learning (MobileNetV2), classifying items into 9 
   categories.
2. **Text Classification** — classifies waste items from short text 
   descriptions using TF-IDF + Logistic Regression.
3. **RAG-based Instruction Generation** — retrieves relevant city recycling 
   policy documents and generates specific disposal instructions using a 
   small language model (flan-t5-small).

The three components are integrated into a single `waste_management_assistant()` 
function that accepts either an image or a text description and returns a 
predicted category, confidence score, and generated recycling instructions 
with source policy references.

## Datasets

- **RealWaste**: 4,752 images across 9 waste categories (Cardboard, Food 
  Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile 
  Trash, Vegetation)
- **waste_descriptions.csv**: 5,000 short text descriptions of waste items 
  with category labels
- **waste_policy_documents.json**: 14 Metro City recycling policy documents

## Key Results

| Component | Metric | Result |
|---|---|---|
| CNN (image classification) | Test accuracy | 79.4% |
| Text classification | Test accuracy | 99.7% |
| RAG generation | Grounded/accurate output | ~60% of tested categories |

## Key Findings & Limitations

- The image classifier performs solidly overall, with Glass being the 
  weakest category (0.68 F1) and confusion most common between visually 
  similar categories.
- The text classifier is highly accurate, since short waste descriptions 
  contain strong, direct material vocabulary.
- The generation step is the weakest link in the integrated system: while 
  retrieval reliably surfaces the correct policy document, the small 
  language model (flan-t5-small) doesn't always generate text faithful to 
  that source — in one case, generating a factually incorrect statement 
  that contradicted the retrieved policy. This is a known, expected 
  limitation of using a small, non-fine-tuned model, as noted in the 
  original assignment brief.

## Tools Used

Python, TensorFlow/Keras, scikit-learn, NLTK, sentence-transformers, 
Hugging Face Transformers (flan-t5-small), pandas, matplotlib, seaborn

## Notebook

[waste_management_summative.ipynb](./waste_management_summative.ipynb)
