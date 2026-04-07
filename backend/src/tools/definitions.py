from abc import ABC, abstractmethod


class Tool(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def triggers(self) -> list[str]: ...

    @abstractmethod
    async def execute(self, question: str) -> str: ...
