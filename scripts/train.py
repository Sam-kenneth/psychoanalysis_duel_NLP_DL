import os
import sys
import argparse
import pickle
import wandb
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline import TextGenerationPipeline
from configs import config
import tensorflow as tf

class StopAtAccuracy(tf.keras.callbacks.Callback):
    def __init__(self, target):
        super(StopAtAccuracy, self).__init__()
        self.target = target

    def on_epoch_end(self, epoch, logs=None):
        
        current_acc = logs.get('accuracy')
        if current_acc is not None and current_acc >= self.target:
            print(f"\n Target accuracy {self.target*100}% reached! Stopping training early.")
            self.model.stop_training = True



def run_training(file_name, model_label):
    
    
    
    wandb.init(
        project="psychoanalysis-duel",
        name=f"train-{model_label}",
        config={
            "vocab_size": config.MAX_VOCAB_SIZE,
            "seq_length": config.SEQUENCE_LENGTH,
            "epochs": config.EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE
        }
    )

    
    pipe = TextGenerationPipeline(config.MAX_VOCAB_SIZE, config.SEQUENCE_LENGTH)
    
    
    raw_path = os.path.join(config.RAW_DATA_DIR, file_name)
    if not os.path.exists(raw_path):
        print(f"Error: File not found at {raw_path}")
        return

    print(f"[*] Preparing data from {file_name}...")
    X, y, total_words = pipe.prepare_data(raw_path)
    
    
    print(f"[*] Building model for {model_label} (Vocabulary: {total_words})...")
    pipe.build_model(total_words)
    
    accuracy_stopper = StopAtAccuracy(target=config.TARGET_ACCURACY)
    print(f"[*] Starting training for {config.EPOCHS} epochs...")
    pipe.model.fit(
        X, y,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        verbose=1,
        callbacks=[WandbMetricsLogger(),
            WandbModelCheckpoint("models/checkpoint.keras"),
            accuracy_stopper]
    )
    
    
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    
    
    model_save_path = os.path.join(config.MODEL_DIR, f"{model_label}.keras")
    pipe.model.save(model_save_path)
    
    
    meta_save_path = os.path.join(config.PROCESSED_DATA_DIR, f"{model_label}_meta.pkl")
    with open(meta_save_path, 'wb') as f:
        pickle.dump({
            'tokenizer': pipe.tokenizer,
            'max_len': pipe.max_len
        }, f)

    print(f"Training Complete!")
    print(f"Model saved to: {model_save_path}")
    print(f"Metadata saved to: {meta_save_path}")
    
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Psychoanalysis Text Generation Model")
    parser.add_argument("--file", type=str, required=True, help="Filename in data/raw/")
    parser.add_argument("--name", type=str, required=True, help="Name for the saved model (e.g., 'jung_v1')")
    
    args = parser.parse_args()
    
    run_training(args.file, args.name)