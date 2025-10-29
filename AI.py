import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageFilter
import io
import time
import cv2


class DigitRecognitionGame:
    def __init__(self):
        self.model = None
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        self.is_trained = False
        self.training_history = []

        # Створення GUI
        self.root = tk.Tk()
        self.root.title("Розпізнавання рукописних цифр")
        self.root.geometry("900x700")
        self.root.resizable(True, True)

        self.setup_ui()

    def setup_ui(self):
        # Основний фрейм
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Налаштування розтягування
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)

        # Заголовок
        title_label = ttk.Label(main_frame, text="Розпізнавання рукописних цифр",
                                font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))

        # Ліва панель - керування
        control_frame = ttk.LabelFrame(main_frame, text="Керування", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.N, tk.S, tk.W), padx=(0, 10))

        # Кнопки керування
        ttk.Button(control_frame, text="Завантажити дані",
                   command=self.load_data).grid(row=0, column=0, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(control_frame, text="Тренувати модель",
                   command=self.train_model).grid(row=1, column=0, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(control_frame, text="Очистити полотно",
                   command=self.clear_canvas).grid(row=2, column=0, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(control_frame, text="Розпізнати цифру",
                   command=self.predict_digit).grid(row=3, column=0, sticky=(tk.W, tk.E), pady=5)

        # Радіус пензля
        ttk.Label(control_frame, text="Розмір пензля:").grid(row=4, column=0, sticky=tk.W, pady=(10, 0))
        self.brush_size = tk.IntVar(value=15)
        ttk.Scale(control_frame, from_=5, to=25, variable=self.brush_size,
                  orient=tk.HORIZONTAL).grid(row=5, column=0, sticky=(tk.W, tk.E), pady=5)

        # Інформація про модель
        info_frame = ttk.LabelFrame(control_frame, text="Інформація", padding="5")
        info_frame.grid(row=6, column=0, sticky=(tk.W, tk.E), pady=(20, 0))

        self.model_status = ttk.Label(info_frame, text="Модель не навчена")
        self.model_status.grid(row=0, column=0, sticky=tk.W)

        self.accuracy_label = ttk.Label(info_frame, text="Точність: -")
        self.accuracy_label.grid(row=1, column=0, sticky=tk.W)

        self.training_time_label = ttk.Label(info_frame, text="Час навчання: -")
        self.training_time_label.grid(row=2, column=0, sticky=tk.W)

        # Центральна панель - полотно для малювання
        canvas_frame = ttk.LabelFrame(main_frame, text="Малювання цифри (малюйте великі та чіткі цифри)", padding="10")
        canvas_frame.grid(row=1, column=1, sticky=(tk.N, tk.S, tk.E, tk.W))
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, width=280, height=280, bg="white", cursor="cross")
        self.canvas.grid(row=0, column=0, sticky=(tk.N, tk.S, tk.E, tk.W))

        # Прив'язка подій миші
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonPress-1>", self.paint)

        # Права панель - результати
        result_frame = ttk.LabelFrame(main_frame, text="Результат", padding="10")
        result_frame.grid(row=1, column=2, sticky=(tk.N, tk.S, tk.E), padx=(10, 0))

        self.prediction_label = ttk.Label(result_frame, text="?", font=("Arial", 48, "bold"))
        self.prediction_label.grid(row=0, column=0, pady=20)

        self.confidence_label = ttk.Label(result_frame, text="Впевненість: -")
        self.confidence_label.grid(row=1, column=0)

        # Топ-3 прогнози
        self.top_predictions_label = ttk.Label(result_frame, text="", font=("Arial", 10))
        self.top_predictions_label.grid(row=2, column=0, pady=10)

        # Прогрес бар для тренування
        self.progress = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))

        # Історія тренування
        self.history_text = tk.Text(main_frame, height=10, width=80)
        self.history_text.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))

        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=self.history_text.yview)
        scrollbar.grid(row=3, column=3, sticky=(tk.N, tk.S), pady=(10, 0))
        self.history_text.configure(yscrollcommand=scrollbar.set)

        # Поради щодо малювання
        tips_frame = ttk.LabelFrame(main_frame, text="Поради для кращого розпізнавання", padding="5")
        tips_frame.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))

        tips_text = ("• Малюйте ВЕЛИКІ цифри, що займають майже все полотно\n"
                     "• Використовуйте ТОВСТІ лінії\n"
                     "• Малюйте ЧІТКО та без розривів\n"
                     "• Для цифри '0' - малюйте овал, не занадто тонкий\n"
                     "• Для цифри '8' - перетин має бути чітко видимий\n"
                     "• Для цифри '2' - верхня частина має бути виразною")

        tips_label = ttk.Label(tips_frame, text=tips_text, justify=tk.LEFT)
        tips_label.grid(row=0, column=0, sticky=tk.W)

        # Початкове повідомлення
        self.add_to_history("Ласкаво просимо до покращеної гри 'Розпізнавання рукописних цифр'!")
        self.add_to_history("1. Завантажте дані MNIST")
        self.add_to_history("2. Навчіть модель")
        self.add_to_history("3. Намалюйте ВЕЛИКУ цифру на полотні")
        self.add_to_history("4. Натисніть 'Розпізнати цифру'")

        # Створюємо зображення для малювання
        self.image = Image.new("L", (280, 280), 255)  # Біле зображення
        self.draw = ImageDraw.Draw(self.image)

    def add_to_history(self, message):
        self.history_text.insert(tk.END, f"{time.strftime('%H:%M:%S')} - {message}\n")
        self.history_text.see(tk.END)

    def load_data(self):
        self.add_to_history("Завантаження даних MNIST...")
        self.progress.start()

        import threading
        def load_data_thread():
            try:
                # Завантаження даних MNIST
                mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
                X, y = mnist.data, mnist.target.astype(int)

                # Нормалізація пікселів
                X = X / 255.0

                # Розділення на тренувальну та тестову вибірки
                self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42)

                self.root.after(0, self.on_data_loaded)
            except Exception as e:
                self.root.after(0, lambda: self.on_data_error(str(e)))

        threading.Thread(target=load_data_thread).start()

    def on_data_loaded(self):
        self.progress.stop()
        self.add_to_history(
            f"Дані завантажено: {len(self.X_train)} тренувальних зразків, {len(self.X_test)} тестових зразків")
        messagebox.showinfo("Успіх", "Дані MNIST успішно завантажено!")

    def on_data_error(self, error):
        self.progress.stop()
        self.add_to_history(f"Помилка завантаження даних: {error}")
        messagebox.showerror("Помилка", f"Не вдалося завантажити дані: {error}")

    def train_model(self):
        if self.X_train is None:
            messagebox.showwarning("Попередження", "Спочатку завантажте дані!")
            return

        self.add_to_history("Початок тренування моделі...")
        self.progress.start()

        import threading
        def train_model_thread():
            try:
                start_time = time.time()

                # Покращена модель з більшими шарами
                self.model = MLPClassifier(
                    hidden_layer_sizes=(256, 128, 64),  # Більша мережа
                    activation='relu',
                    solver='adam',
                    alpha=0.0001,
                    batch_size=128,
                    learning_rate_init=0.001,
                    max_iter=20,  # Більше ітерацій
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=5,
                    random_state=42
                )

                self.model.fit(self.X_train, self.y_train)

                # Оцінка точності
                y_pred = self.model.predict(self.X_test)
                accuracy = accuracy_score(self.y_test, y_pred)

                training_time = time.time() - start_time

                self.root.after(0, lambda: self.on_training_completed(accuracy, training_time))
            except Exception as e:
                self.root.after(0, lambda: self.on_training_error(str(e)))

        threading.Thread(target=train_model_thread).start()

    def on_training_completed(self, accuracy, training_time):
        self.progress.stop()
        self.is_trained = True
        self.model_status.config(text="Модель навчена")
        self.accuracy_label.config(text=f"Точність: {accuracy:.2%}")
        self.training_time_label.config(text=f"Час навчання: {training_time:.2f} сек")

        self.add_to_history(f"Покращена модель навчена! Точність: {accuracy:.2%}, Час: {training_time:.2f} сек")
        messagebox.showinfo("Успіх",
                            f"Покращена модель успішно навчена!\nТочність: {accuracy:.2%}\nЧас: {training_time:.2f} сек")

    def on_training_error(self, error):
        self.progress.stop()
        self.add_to_history(f"Помилка тренування: {error}")
        messagebox.showerror("Помилка", f"Не вдалося навчити модель: {error}")

    def paint(self, event):
        x, y = event.x, event.y
        r = self.brush_size.get()  # Використовуємо змінний розмір пензля

        # Малюємо на Canvas
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill='black', outline='black')

        # Малюємо на PIL Image
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=0)

    def clear_canvas(self):
        self.canvas.delete("all")
        # Очищаємо PIL Image
        self.image = Image.new("L", (280, 280), 255)
        self.draw = ImageDraw.Draw(self.image)

        self.prediction_label.config(text="?")
        self.confidence_label.config(text="Впевненість: -")
        self.top_predictions_label.config(text="")

    def preprocess_image(self, img):
        """Покращена підготовка зображення"""
        # Конвертуємо в numpy array
        img_array = np.array(img)

        # Інвертуємо кольори (білий на чорний)
        img_array = 255 - img_array

        # Знаходимо контури цифри
        y_coords, x_coords = np.where(img_array > 50)

        if len(x_coords) == 0 or len(y_coords) == 0:
            return None

        # Обрізаємо зайві поля
        margin = 5
        x_min, x_max = max(0, np.min(x_coords) - margin), min(279, np.max(x_coords) + margin)
        y_min, y_max = max(0, np.min(y_coords) - margin), min(279, np.max(y_coords) + margin)

        cropped = img_array[y_min:y_max, x_min:x_max]

        # Створюємо квадратне зображення з цифрою по центру
        height, width = cropped.shape
        size = max(height, width) + 20  # Додаємо поля

        # Створюємо нове зображення
        new_img = np.zeros((size, size), dtype=np.uint8)

        # Розміщуємо цифру по центру
        y_start = (size - height) // 2
        x_start = (size - width) // 2
        new_img[y_start:y_start + height, x_start:x_start + width] = cropped

        # Змінюємо розмір до 20x20 (зберігаючи пропорції)
        resized = Image.fromarray(new_img).resize((20, 20), Image.Resampling.LANCZOS)
        resized_array = np.array(resized)

        # Створюємо зображення 28x28 з цифрою по центру (як у MNIST)
        final_img = np.zeros((28, 28), dtype=np.uint8)
        y_offset = (28 - 20) // 2
        x_offset = (28 - 20) // 2
        final_img[y_offset:y_offset + 20, x_offset:x_offset + 20] = resized_array

        # Нормалізація
        final_img = final_img / 255.0

        return final_img.flatten()

    def predict_digit(self):
        if not self.is_trained:
            messagebox.showwarning("Попередження", "Спочатку навчіть модель!")
            return

        try:
            # Покращена підготовка зображення
            img_flat = self.preprocess_image(self.image)

            if img_flat is None:
                messagebox.showwarning("Попередження", "Будь ласка, намалюйте цифру перед розпізнаванням!")
                return

            # Прогнозування
            prediction = self.model.predict([img_flat])[0]
            probabilities = self.model.predict_proba([img_flat])[0]
            confidence = probabilities[prediction]

            # Отримуємо топ-3 прогнози
            top_3_indices = np.argsort(probabilities)[-3:][::-1]
            top_3_probs = probabilities[top_3_indices]

            top_predictions_text = "Топ-3 прогнози:\n"
            for i, (idx, prob) in enumerate(zip(top_3_indices, top_3_probs)):
                top_predictions_text += f"{i + 1}. {idx} ({prob:.1%})\n"

            # Оновлення інтерфейсу
            self.prediction_label.config(text=str(prediction))
            self.confidence_label.config(text=f"Впевненість: {confidence:.2%}")
            self.top_predictions_label.config(text=top_predictions_text)

            self.add_to_history(f"Розпізнано цифру: {prediction} (впевненість: {confidence:.2%})")

            # Додаткові поради
            if confidence < 0.6:
                self.add_to_history("ПОРАДА: Спробуйте намалювати цифру більшого розміру та чіткіше!")

        except Exception as e:
            messagebox.showerror("Помилка", f"Не вдалося розпізнати цифру: {e}")

    def run(self):
        self.root.mainloop()


# Запуск програми
if __name__ == "__main__":
    print("Запуск покращеної версії гри...")
    game = DigitRecognitionGame()
    game.run()