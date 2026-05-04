from dataclasses import dataclass, field
from math import ceil
from os.path import exists
from threading import Thread
from typing import Callable
from queue import Queue

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import factorial
from tqdm import tqdm


def true_erlang_pdf(x: float, lambda_val: float, r: int) -> float:
    if x < 0:
        return 0.0
    shape = r
    rate = lambda_val * r
    return (rate ** shape) * (x ** (shape - 1)) * np.exp(-rate * x) / factorial(shape - 1)


def laplace_kernel(u: float) -> float:
    return (1 / np.sqrt(2)) * np.exp(-np.sqrt(2) * np.abs(u))


def kernel_density_estimate(x: float, sample: np.ndarray, h: float) -> float:
    n = len(sample)
    result = 0.0
    for xi in sample:
        result += laplace_kernel((x - xi) / h)
    return result / (n * h)


def isao(sample: np.ndarray, h: float, true_pdf, x_grid: np.ndarray) -> float:
    integral = 0.0
    for x in x_grid:
        f_est = kernel_density_estimate(x, sample, h)
        f_true = true_pdf(x)

        # ОИКО Относительное интегральное квадратичное отклонение
        integral += (f_est - f_true) ** 2
    return integral * (x_grid[1] - x_grid[0])



def save_dataset(filename: str, h_values: list[float], isao_values: list[float]):
    assert (length := len(h_values)) == len(isao_values)
    
    with open(filename, "w") as file:
        for index in range(length):
            file.write(f"{h_values[index]} {isao_values[index]}\n")


def load_dataset(filename: str) -> tuple[list[float], list[float]]:
    with open(filename) as file:
        data = list(map(lambda string: list(map(float, string.strip().split(" "))), file.readlines()))
    
    return tuple(zip(*data))


@dataclass
class SampleData:
    lambda_val: float   = 0.5
    r:          int     = 3
    n:          int     = 500
    
    samole:         np.ndarray                  = field(init=False)
    x_grid:         np.ndarray                  = field(init=False)
    true_pdf_func:  Callable[[float], float]    = field(init=False)

    def __post_init__(self):
        np.random.seed(42)

        scale = 1.0 / (self.lambda_val * self.r)
        
        self.sample = np.random.gamma(self.r, scale, self.n)
        self.x_grid = np.linspace(0, 15, self.n)
        self.true_pdf_func = lambda x: true_erlang_pdf(x, self.lambda_val, self.r)


def worker(thread_index: int, data: SampleData, dataset: list[float], queue: Queue):
    index: int = 0

    for h in (bar := tqdm(dataset)):
        current_isao = isao(data.sample, h, data.true_pdf_func, data.x_grid)
        
        queue.put((h, current_isao))

        bar.set_description_str(f"[{thread_index:02}][{index} / {len(dataset):04}] h: {h:.6f}")

        index += 1


def create_dataset(threads_number: int, filename: str | None = None) -> tuple[list[float], list[float]]:
    data = SampleData()
    
    h_values_start = np.linspace(0.05, 0.25, 5).tolist()
    h_values_main = np.linspace(0.29270, 0.29275, 500).tolist()
    h_values_end = np.linspace(0.35, 2.0, 10).tolist()
    
    queue = Queue()
    
    base_thread = Thread(target=lambda : worker(-1, data, h_values_start + h_values_end, queue))
    base_thread.start()

    threads: list[Thread] = [
        base_thread
    ]

    thread_length: int = ceil(len(h_values_main) / threads_number)

    for index in range(threads_number):
        thread = Thread(
            target=lambda _index : worker(
                thread_index=_index,
                data=data,
                dataset=h_values_main[_index * thread_length:(_index + 1) * thread_length],
                queue=queue,
            ), args=(index, )
        )
        
        threads.append(thread)

        thread.start()

    for thread in threads:
        thread.join()
    
    h_values:       list[float] = []
    isao_values:    list[float] = []

    while not queue.empty():
        h_value, isao_value = queue.get_nowait()
        
        h_values.append(h_value)
        isao_values.append(isao_value)

    if filename is not None:
        save_dataset(filename, h_values, isao_values)
    
    return h_values, isao_values


def get_dataset(threads: int, filename: str | None) -> tuple[list[float], list[float]]:
    if filename is not None and exists(filename):
        return load_dataset(filename)
    
    return create_dataset(threads, filename)


def sort_dataset(dataset: tuple[list[float], list[float]]) -> tuple[list[float], list[float]]:
    return list(zip(*sorted(list(zip(*dataset)), key=lambda _tuple: _tuple[0])))


def main(threads: int, filename: str | None):
    h_values, isao_values = sort_dataset(get_dataset(threads, filename))

    print(len(h_values))
    
    plt.figure(figsize=(10, 6))
    plt.plot(h_values, isao_values, 'o-', linewidth=2, markersize=4)
    plt.xlabel('h')
    plt.ylabel('ISAO')
    plt.title('ISAO dependence on bandwidth h for Laplace kernel density estimation')
    plt.grid(True)
    
    min_idx = np.argmin(isao_values)

    plt.plot(h_values[min_idx], isao_values[min_idx], 'ro', markersize=10, label=f'Optimal h = {h_values[min_idx]:.8f}')
    plt.legend()
    
    plt.show()
    
    print(f"Optimal bandwidth h = {h_values[min_idx]:.8f}")
    print(f"Minimum ISAO = {isao_values[min_idx]:.8f}")

    print("\nFirst 10 h values and corresponding ISAO:")
    
    for i in range(10):
        print(f"h = {h_values[i]:.8f}, ISAO = {isao_values[i]:.8f}")


if __name__ == "__main__":
    main(
        threads=5,
        filename="./4.8/another.txt",
    )
