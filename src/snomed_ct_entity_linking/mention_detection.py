from typing import Dict, List, Set, Tuple
import re


import ahocorasick
import torch
from gliner import GliNer

from .config import Config, load_config


###############
#   GLINER    #
###############

class Gliner:

    def __init__(
            self,
            model_path: str,
            device: str
    ):

        self.model_path = load_config().models.gliner
        self.model = self._load_model(model_path)
        
    @staticmethod
    def _load_model(model_path: str) -> GliNer:
        gliner = GliNer.from_pretrained(model_path)
        return gliner

    @staticmethod
    def _set_device():
