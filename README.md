Psychoanalysis Duel: Freud vs. Jung 🧠
An end-to-end NLP pipeline designed to generate and compare text in the distinct styles of Sigmund Freud and Carl Jung. This project demonstrates a production-grade Machine Learning workflow, moving from raw text processing to a deployed interactive application.

🚀 Overview
This repository implements a modular text generation system using LSTM (Long Short-Term Memory) networks. By training separate models on the complete works of Freud and Jung, the system allows users to "duel" their perspectives on any given psychological prompt.

Key Features
Modular Pipeline: Clean separation between preprocessing, model architecture, and inference.

Experiment Tracking: Integrated with Weights & Biases (W&B) for real-time monitoring of training metrics like loss and accuracy.

Interactive Dashboard: A Streamlit-powered UI for side-by-side text generation and comparison.

Containerization: Fully Dockerized for consistent deployment across environments.

CI/CD Ready: Automated workflows via GitHub Actions to ensure code quality on every push.

📂 Project Structure
This project follows a standardized ML project scaffold:

Plaintext

├── data/
│   ├── raw/             # Original text files (Gutenberg Ebooks)
│   └── processed/       # Saved tokenizers and metadata
├── src/
│   └── pipeline.py      # Core NLP Pipeline Class
├── scripts/
│   ├── train.py         # Model training script with W&B integration
│   └── app.py           # Streamlit web application
├── configs/
│   └── config.py        # Centralized hyperparameters
├── .github/workflows/   # CI/CD pipeline definitions
├── Dockerfile           # Containerization instructions
└── requirements.txt     # Python dependencies
🛠️ Installation
Clone the repository:

Bash

git clone https://github.com/your-username/psychoanalysis-duel.git
cd psychoanalysis-duel
Install dependencies:

Bash

pip install -r requirements.txt
Set up Experiment Tracking: Log in to your Weights & Biases account:

Bash

wandb login
📖 Usage
1. Training the Models
Place your raw .txt files in data/raw/ and run the training script:

Bash

# Train the Jungian model
python scripts/train.py --file "The Theory of Psychoanalysis-DR.C.G.JUNG.txt" --name jung_2layer_50cap

# Train the Freudian model
python scripts/train.py --file "A General Introduction to Psychoanalysis-Sigmund Freud.txt" --name freud_2layer_50cap
2. Running the Dashboard
Launch the Streamlit app to compare the models side-by-side:

Bash

streamlit run scripts/app.py
3. Docker Deployment
Run the entire application in a container:

Bash

docker build -t psycho-duel .
docker run -p 8501:8501 psycho-duel
🧪 Technologies Used
Language: Python

Deep Learning: TensorFlow / Keras (LSTM)

UI/UX: Streamlit

MLOps: Weights & Biases, Docker, GitHub Actions

Data Handling: NumPy, Scikit-learn, Regex