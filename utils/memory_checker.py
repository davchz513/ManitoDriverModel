import os
import psutil
import cv2
import numpy as np


def ram_checker(process: psutil.Process):
    print( f"RAM on Use: {process.memory_info().rss / (1024 ** 2)}", flush=True)