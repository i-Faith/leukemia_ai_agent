# 🧬 Leukemia AI Agent

This project demonstrates an **AI-powered agent for leukemia detection** using blood smear images.  
The agent accepts both **image input** (blood slide) and **optional text input**, processes them, and provides a prediction of the leukemia type.  
It is designed to assist in research and educational purposes, not as a substitute for medical diagnosis.
The workflow includes **experimentation, training, saving, testing, and deployment** through a **Gradio interface**.

---

## Workflow Overview

1. **Experimentation**
   - Early ideas were tested in `leukemia.ipynb`.
   - Explored data preprocessing, augmentations, and different model architectures.

2. **Training**
   - The full training process is in `trained.ipynb`.
   - After training on a private dataset, the final model was saved as `best_model.h5`.

3. **Testing & Evaluation**
   - Test images are stored as 'Image1,Image2,Image3,Image4'
   - Predictions were compared against the **ground truth labels** in `slide_results.txt`.
   - This stage confirmed the model’s accuracy before deployment.

4. **Deployment**
   - The trained model is loaded into `leukemia.py`.
   - A Gradio interface allows end-users to interact with the model via image and text input.

---

## Project Structure

#### ├── leukemia.ipynb # Prototype experiments: model architecture, preprocessing trials and the trained model
#### ├── Trained.ipynb # Loading the bst_model and confirming the classes
#### ├── leukemia.py # Deployment script: loads model.h5, runs Gradio interface
#### ├── best_model.h5 # Trained leukemia classification model
#### ├── Image1,Image2,Image3,Image4 # Test images used for evaluating the model
#### ├── slide_results.txt # Ground truth labels for test images
#### └── README.md # Project documentation

## 🚀 Running the Agent

### 1. Clone the Repository
 '''bash
git clone https://github.com/your-username/leukemia-ai-agent.git
cd leukemia-ai-agent

### 2.  Installing dependencies
''' bash
pip install tensorflow gradio numpy matplotlib

### 3. Runnung the agent
'''bash
python leukemia.py

This will launch a Gradio link. Open it in your browser.

### 4. Use the Interface

Upload a blood smear image.

Optionally type an instruction.

View the predicted class + confidence score.

![Leukemia AI Agent Interface](interface1.png)
![Leukemia AI Agent Interface](interface2.png)
![Leukemia AI Agent Interface](interface3.png)
