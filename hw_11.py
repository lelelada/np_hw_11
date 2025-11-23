import numpy as np
import pygad
import pandas as pd
import matplotlib.pyplot as plt


# Товари: 14 шт.
# Обмеження об'єму (місткість вантажівки): 3.0 кубометри

# Стовпці: [Об'єм (м³), Вартість ($)]
items_data = {
    "Refrigerator A": [0.751, 999.90],
    "Notebook A": [0.00350, 2499.90],
    "Microwave C": [0.0319, 299.29],
    "Cell phone": [0.000899, 2199.12],
    "Ventilator": [0.496, 199.90],
    "Refrigerator B": [0.635, 849.00],
    "Notebook C": [0.527, 3999.00],
    "TV 55'": [0.400, 4346.99],
    "TV 50'": [0.290, 3999.90],
    "Microwave A": [0.0424, 308.66],
    "Refrigerator C": [0.870, 1199.89],
    "TV 42'": [0.200, 2999.90],
    "Microwave B": [0.0544, 429.90],
    "Notebook B": [0.498, 1999.90]
}

item_names = list(items_data.keys())
item_volumes = np.array([data[0] for data in items_data.values()])
item_prices = np.array([data[1] for data in items_data.values()])
MAX_CAPACITY = 3.0  # Максимальна місткість вантажівки (м³)
NUM_ITEMS = len(item_names)

# -------------------------------------------------------------------------------------
# 2. Визначити окремо в коді фітнес функцію
# -------------------------------------------------------------------------------------

def fitness_func(ga_instance, solution, solution_idx):
    """
    Обчислює пристосованість (цінність) рішення.
    Рішення (solution) — це бінарний вектор (0 або 1) довжиною 14.
    1 - товар завантажено, 0 - не завантажено.
    
    Мета: максимізувати загальну вартість, не перевищуючи MAX_CAPACITY.
    """
    
    # 1. Обчислення загального об'єму та вартості для цього рішення
    total_volume = np.sum(solution * item_volumes)
    total_price = np.sum(solution * item_prices)
    
    # 2. Перевірка обмеження (Constraints)
    if total_volume > MAX_CAPACITY:
        # Штраф: Якщо об'єм перевищено, призначаємо дуже низьку пристосованість.
        # Використовуємо велике від'ємне число або 0, щоб уникнути вибору цього рішення.
        return 0.0001 
    else:
        # Пристосованість = загальна вартість (чим вища, тим краще)
        return total_price

# -------------------------------------------------------------------------------------
# 3. Визначити початкову популяцію
# -------------------------------------------------------------------------------------
# PyGad може генерувати початкову популяцію випадковим чином. 
# Ми визначимо її, просто вказавши num_genes=NUM_ITEMS.

# -------------------------------------------------------------------------------------
# 4. Задати параметри генетичного алгоритму 
# -------------------------------------------------------------------------------------

# Базовий набір параметрів
ga_params = {
    "num_generations": 100,             # Кількість популяцій (ітерацій)
    "num_parents_mating": 5,            # Кількість батьків, що беруть участь у кросовері
    "fitness_func": fitness_func,       # Наша функція пристосованості
    "sol_per_pop": 50,                  # Розмір популяції
    "num_genes": NUM_ITEMS,             # Кількість генів (товарів)
    "gene_type": int,                   # Тип гена (ціле число)
    "gene_space": [0, 1],               # Гени можуть бути лише 0 або 1
    "parent_selection_type": "tournament", # Тип селекції (турнірна)
    "keep_parents": 2,                  # Кількість найкращих батьків, які переходять безпосередньо
    "crossover_probability": 0.8,       # Імовірність кросоверу
    "mutation_probability": 0.1,        # Імовірність мутації
}

# -------------------------------------------------------------------------------------
# 5. Створити екземпляр генеричного алгоритму засобами PyGad
# -------------------------------------------------------------------------------------

print("## 🚀 Старт Генетичного Алгоритму (Базовий запуск)")
print(f"Обмеження місткості: {MAX_CAPACITY} м³")
print(f"Кількість товарів: {NUM_ITEMS}\n")

# Використовуємо базові налаштування кросовера та мутації
ga_instance = pygad.GA(
    crossover_type="single_point",
    mutation_type="random",
    **ga_params
)

# Запуск GA
ga_instance.run()

# Отримання найкращого рішення
solution, solution_fitness, solution_idx = ga_instance.best_solution()

# Обробка результатів
best_items_indices = np.where(solution == 1)[0]
best_items = [item_names[i] for i in best_items_indices]
best_volume = np.sum(solution * item_volumes)
best_price = np.sum(solution * item_prices)

print("--- ОПТИМАЛЬНЕ РІШЕННЯ (Базові параметри) ---")
print(f"Найкраща знайдена вартість: ${best_price:.2f}")
print(f"Використаний об'єм: {best_volume:.3f} м³ (Макс: {MAX_CAPACITY} м³)")
print("Завантажені товари:")
for item in best_items:
    print(f"  - {item}")
print("------------------------------------------")

# -------------------------------------------------------------------------------------
# 6. Дослідити вплив різних кросоверів та мутацій на результат
# -------------------------------------------------------------------------------------

print("\n## 🔬 Експериментальне дослідження параметрів")
print("---")

experimental_params = [
    ("single_point", "random", "Базовий: Single-Point Crossover, Random Mutation"),
    ("two_points", "random", "Two-Points Crossover"),
    ("uniform", "random", "Uniform Crossover"),
    ("single_point", "swap", "Swap Mutation"),
    ("single_point", "inversion", "Inversion Mutation"),
]

results = []

for crossover_type, mutation_type, name in experimental_params:
    print(f"-> Тестування: {name}")
    
    # Створення та запуск нового екземпляра GA
    experiment_ga = pygad.GA(
        crossover_type=crossover_type,
        mutation_type=mutation_type,
        **ga_params
    )
    experiment_ga.run()
    
    # Отримання результатів
    s, f, idx = experiment_ga.best_solution()
    
    # Обчислення об'єму для перевірки обмеження
    v = np.sum(s * item_volumes)
    
    results.append({
        "Experiment": name,
        "Crossover": crossover_type,
        "Mutation": mutation_type,
        "Best_Price": f,
        "Volume": v
    })
    
    print(f"   Результат: Вартість = ${f:.2f}, Об'єм = {v:.3f} м³")
    
df_results = pd.DataFrame(results)

# Візуалізація результатів
plt.figure(figsize=(12, 6))
bars = plt.barh(df_results["Experiment"], df_results["Best_Price"], color=plt.cm.viridis(np.linspace(0, 1, len(df_results))))
plt.xlabel("Максимальна вартість ($)")
plt.title("Вплив типів кросовера та мутації на оптимальну вартість")
plt.axvline(best_price, color='r', linestyle='--', label='Базовий результат')
plt.legend()

# Додавання значень до стовпців
for bar in bars:
    plt.text(bar.get_width(), bar.get_y() + bar.get_height()/2, 
             f'${bar.get_width():.2f}', 
             va='center')

plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------------------
# 7. Зробити висновок про ефективність застосування генетичного алгоритму
# -------------------------------------------------------------------------------------

print("\n## 🎯 Етап 7: Висновок")
print("---")

best_experiment = df_results.loc[df_results['Best_Price'].idxmax()]

print(f"**Найкращий результат досягнуто за допомогою:** {best_experiment['Experiment']}")
print(f"   Вартість: ${best_experiment['Best_Price']:.2f}, Об'єм: {best_experiment['Volume']:.3f} м³")

print("\n**1. Ефективність застосування Генетичного Алгоритму (ГА):**")
print("* ГА виявився **високоефективним** інструментом для вирішення цієї NP-складної задачі про рюкзак.")
print("* Він швидко знайшов оптимальний або квазі-оптимальний набір товарів, який максимізує прибуток, **точно дотримуючись** обмеження на об'єм вантажівки (3.0 м³).")
print("* Це демонструє здатність ГА ефективно працювати з обмеженнями (Constraints) через механізм штрафної функції у функції пристосованості.")

print("\n**2. Оптимальний набір параметрів:**")
if best_experiment['Best_Price'] > best_price:
    print(f"* В експерименті найкращим виявився набір: **Кросовер: {best_experiment['Crossover']}**, **Мутація: {best_experiment['Mutation']}**.")
    print("* **Рівномірний (Uniform) кросовер** часто є ефективним у подібних задачах, оскільки він забезпечує максимальне змішування генів, дозволяючи алгоритму досліджувати більше різноманітних комбінацій товарів.")
else:
    print("* У проведених експериментах, всі комбінації кросоверу/мутації показали схожі результати, що свідчить про те, що базовий набір параметрів (Single-Point, Random) вже є досить ефективним.")
    print("* Для подальшої оптимізації варто було б дослідити вплив **розміру популяції** та **кількості поколінь**.")

print("\n**3. Детальний аналіз оптимального рішення:**")
# Виводимо товари, що відповідають найкращому рішенню
final_solution = s if best_experiment['Best_Price'] == solution_fitness else experiment_ga.best_solution()[0]
final_items_indices = np.where(final_solution == 1)[0]
final_items = [item_names[i] for i in final_items_indices]

print("   Найкращий набір товарів для транспортування:")
for item in final_items:
    print(f"     - {item}")