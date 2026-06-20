# import matplotlib.pyplot as plt
# import numpy as np
# import pickle
# from time import time, sleep
# from sklearn.model_selection import train_test_split
# import sklearn.linear_model as lm
# from sklearn import metrics
# from scipy.sparse import csr_matrix
# from sklearn.svm import LinearSVC
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import LabelBinarizer
# from os import system, getpid

# np.set_printoptions(suppress=True)
# system("taskset -p 0xff %d" % getpid())

# def one_hot_vect(a, nCats=None):
#     if nCats is None:
#         aNew = np.zeros((len(a), np.max(a)+1))
#     else:
#         aNew = np.zeros((len(a), nCats))
#     for i in range(len(a)):
#         aNew[i, a[i]] = 1
#     return aNew

# def load(path, n_chars=5, n_examples='all', test_size=0.2, seed=42):
#     texts = pickle.load(open('data/data.pkl', 'rb'))
#     text = ' '.join(texts)
#     text = text[:n_examples+n_chars]
#     ords = np.array([ord(char) for char in text])
#     ords = ords - ords.min()
#     data = one_hot_vect(ords)
#     print(data.shape)
#     X = []
#     for i in range(n_chars, len(data)):
#         X.append(data[i-n_chars:i].flatten())
#     X = np.array(X)
#     Y = data[n_chars:]
#     Y = np.argmax(Y, axis=1)
#     trainX, testX, trainY, testY = train_test_split(X, Y, test_size=test_size, random_state=seed)
#     return trainX, trainY, testX, testY

# n_examples = 100000
# trainX, trainY, testX, testY = load('data/data.pkl', n_chars=12, n_examples=n_examples)
# print(trainX.shape, trainY.shape, testX.shape, testY.shape)

# t = time()
# model = RandomForestClassifier(n_estimators=12, n_jobs=2, verbose=2)
# model.fit(trainX, trainY)
# pred = model.predict(testX)
# print(metrics.accuracy_score(testY, pred), time()-t)

# import torch
# from transformers import GPT2LMHeadModel, GPT2Tokenizer, TextDataset, DataCollatorForLanguageModeling, Trainer, TrainingArguments

# # -------------------------------
# # 1. Load Pretrained GPT-2
# # -------------------------------
# model_name = "gpt2"   # options: gpt2, gpt2-medium, gpt2-large
# tokenizer = GPT2Tokenizer.from_pretrained(model_name)
# model = GPT2LMHeadModel.from_pretrained(model_name)

# # -------------------------------
# # 2. Prepare Dataset
# # -------------------------------
# # If you have your own text corpus (e.g., internship data), save it as a plain .txt file
# # Example: "data/corpus.txt"
# def load_dataset(file_path, tokenizer, block_size=128):
#     return TextDataset(
#         tokenizer=tokenizer,
#         file_path=file_path,
#         block_size=block_size
#     )

# def collator(tokenizer):
#     return DataCollatorForLanguageModeling(
#         tokenizer=tokenizer,
#         mlm=False
#     )

# # -------------------------------
# # 3. Fine-tuning (optional)
# # -------------------------------
# # Uncomment if you want to fine-tune GPT-2 on your own dataset
# # dataset = load_dataset("data/corpus.txt", tokenizer)
# # data_collator = collator(tokenizer)

# # training_args = TrainingArguments(
# #     output_dir="./results",
# #     overwrite_output_dir=True,
# #     num_train_epochs=1,
# #     per_device_train_batch_size=2,
# #     save_steps=500,
# #     save_total_limit=2,
# #     logging_dir="./logs",
# # )

# # trainer = Trainer(
# #     model=model,
# #     args=training_args,
# #     data_collator=data_collator,
# #     train_dataset=dataset,
# # )

# # trainer.train()

# # -------------------------------
# # 4. Text Generation
# # -------------------------------
# def generate_text(prompt, max_length=100, temperature=0.7, top_p=0.9):
#     inputs = tokenizer.encode(prompt, return_tensors="pt")
#     outputs = model.generate(
#         inputs,
#         max_length=max_length,
#         temperature=temperature,
#         top_p=top_p,
#         do_sample=True
#     )
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# # -------------------------------
# # 5. Run Example
# # -------------------------------
# if __name__ == "__main__":
#     prompt = "Artificial Intelligence will change the future"
#     result = generate_text(prompt, max_length=120, temperature=0.8)
#     print("\n=== Generated Text ===\n")
#     print(result)

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# -------------------------------
# 1. Load Pretrained GPT-2
# -------------------------------
model_name = "gpt2"   # options: gpt2, gpt2-medium, gpt2-large
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# -------------------------------
# 2. Text Generation Function
# -------------------------------
def generate_text(prompt, max_length=100, temperature=0.7, top_p=0.9):
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    outputs = model.generate(
        inputs,
        max_length=max_length,
        temperature=temperature,
        top_p=top_p,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# -------------------------------
# 3. Run Examples
# -------------------------------
if __name__ == "__main__":
    # Example prompts
    prompts = [
        "Artificial Intelligence will change the future",
        "Once upon a time in a faraway land",
        "The future of technology is"
    ]

    for p in prompts:
        print("\n=== Prompt ===")
        print(p)
        print("\n=== Generated Text ===")
        print(generate_text(p, max_length=120, temperature=0.8))
