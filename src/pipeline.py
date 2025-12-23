import numpy as np
import tensorflow as tf
import re
import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from configs import config

class TextGenerationPipeline:
    def __init__(self, vocab_size, seq_len):
        self.max_vocab_size = vocab_size
        self.sequence_length = seq_len
        self.tokenizer = None
        self.model = None
        self.max_len = 0

    def load_pipeline(self, model_name):
            
            model_path = f"models/{model_name}.keras"
            meta_path = f"data/processed/{model_name}_meta.pkl"

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found at {model_path}")

            
            self.model = tf.keras.models.load_model(model_path)
            with open(meta_path, 'rb') as f:
                meta = pickle.load(f)
                self.tokenizer = meta['tokenizer']
                self.max_len = meta['max_len']
            print(f"✅ {model_name} loaded successfully.")  

    def generate(self, seed_text, next_words=30):
            
            for _ in range(next_words):
                
                token_list = self.tokenizer.texts_to_sequences([seed_text])[0]
                token_list = pad_sequences([token_list], maxlen=self.max_len-1, padding='pre')
                
                
                predicted = np.argmax(self.model.predict(token_list, verbose=0), axis=-1)
                
                
                output_word = ""
                for word, index in self.tokenizer.word_index.items():
                    if index == predicted:
                        output_word = word
                        break
                seed_text += " " + output_word
            return seed_text                 

    def clean_text(self, text):
        start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
        end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
        text = text[text.find(start_marker) + len(start_marker):text.find(end_marker)] if start_marker in text else text
        text = re.sub(r'[^a-z\s]', '', text.lower())
        return re.sub(r'\s+', ' ', text).strip()

    def prepare_data(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            clean_data = self.clean_text(f.read())
        
        self.tokenizer = Tokenizer(num_words=self.max_vocab_size, oov_token="<OOV>")
        self.tokenizer.fit_on_texts([clean_data])
        total_words = len(self.tokenizer.word_index) + 1
        
        token_list = self.tokenizer.texts_to_sequences([clean_data])[0]
        input_sequences = [token_list[max(0, i-self.sequence_length):i+1] for i in range(1, len(token_list))]
        
        self.max_len = max([len(x) for x in input_sequences])
        input_sequences = np.array(pad_sequences(input_sequences, maxlen=self.max_len, padding='pre'))
        
        X, y = input_sequences[:,:-1], tf.keras.utils.to_categorical(input_sequences[:,-1], num_classes=total_words)
        return X, y, total_words
    
    def build_model(self, total_words):
        self.model = Sequential([
        
        Embedding(total_words, 256, input_length=self.max_len-1),
        
        
        LSTM(256, return_sequences=True),
        Dropout(0.2),
        
        
        LSTM(256),
        Dropout(0.2),
        
        
        Dense(total_words, activation='softmax')
        ])
    
    
        optimizer = Adam(learning_rate=config.LEARNING_RATE)
    
        self.model.compile(
        loss='categorical_crossentropy', 
        optimizer=optimizer, 
        metrics=['accuracy']
        )
    #Added more layers to improve accuracy
    # def build_model(self, total_words):
    #     self.model = Sequential([
    #         Embedding(total_words, 100, input_length=self.max_len-1),
    #         LSTM(150),
    #         Dropout(0.1),
    #         Dense(total_words, activation='softmax')
    #     ])
    #     self.model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.01), metrics=['accuracy'])