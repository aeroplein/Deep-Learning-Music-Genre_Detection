# import tkinter as tk
# from tkinter import filedialog, messagebox
# import threading
# import os
# import numpy as np
# import librosa
# import tensorflow as tf
#
# MODEL_PATH =
# GENRES =  []
#
# class MusicGenreApp:
#     def __init__(self, root):
#         self.root = root
#         self.root.title("Music Genre Prediction System")
#         self.root.geometry("600x500")
#         self.root.configure("bg=#2c3e50")
#         self.root.resizable(False, False)
#
#         self.header_label = tk.Label(root, text="AI Music Genre Classifier",
#                                     font=("Helvetica", 20, "bold"),
#                                      bg="#2c3e50", fg="#ecf0f1")
#         self.header_label.pack(pady=30)
#
#         self.select_btn = tk.Button(root, text="Choose a Song (MP3/WAV)",
#                                     command=self.browse_file,
#                                     font=("Helveticaq", 12),
#                                     bg="#3498db", fg="white",
#                                     width=20, height=2, cursor="hand2")
#         self.select_btn.pack(pady=10)
