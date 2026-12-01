from abc import ABC, abstractmethod

class ITextAnonymizer(ABC):
    @abstractmethod
    def anonymize(self, text: str, mode: str = "REDACT") -> str:
        pass
