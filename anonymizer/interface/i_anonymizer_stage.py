
from abc import ABC, abstractmethod
from ..models.anonymizationcontext import AnonymizationContext
from pydicom.dataset import Dataset

class IAnonymizerStage(ABC):
    
    @abstractmethod
    def process(self, ds:Dataset, context: AnonymizationContext) -> Dataset:
        pass