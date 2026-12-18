from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import inspect
from queue import Queue
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolDefinition:
    """外部ツールのスキーマおよび実行ハンドラ定義."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]

    def to_schema_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


@dataclass
class CompletedToolResult:
    """バックグラウンド実行が完了したツール呼び出し結果."""

    tool_name: str
    arguments: Dict[str, Any]
    result: Any
    epoch: int = 0


class AsyncToolExecutor:
    """
    80ms のリアルタイム全二重音声ストリームをブロックせず、
    バックグラウンドスレッドで外部API・Python関数を実行して結果キューへ通知する非同期ツール実行器.
    """

    def __init__(self, max_workers: int = 4, default_timeout_sec: float = 10.0):
        self.default_timeout_sec = default_timeout_sec
        self.tools: Dict[str, ToolDefinition] = {}
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="duplex_tool_worker")
        self.active_futures: List[Future] = []

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Callable[..., Any],
    ) -> None:
        self.tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
        )

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [t.to_schema_dict() for t in self.tools.values()]

    def dispatch(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result_queue: "Queue[CompletedToolResult]",
        on_complete: Optional[Callable[[str, Any], None]] = None,
        epoch: int = 0,
    ) -> Future:
        future = self.executor.submit(
            self._run_in_background,
            tool_name=tool_name,
            arguments=arguments,
            result_queue=result_queue,
            on_complete=on_complete,
            epoch=epoch,
        )
        self.active_futures.append(future)
        self.active_futures = [f for f in self.active_futures if not f.done()]
        return future

    def _run_in_background(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        result_queue: "Queue[CompletedToolResult]",
        on_complete: Optional[Callable[[str, Any], None]] = None,
        epoch: int = 0,
    ) -> Any:
        tool_def = self.tools.get(tool_name)
        if tool_def is None:
            res_payload: Any = {"error": f"Tool '{tool_name}' is not registered."}
        else:
            try:
                if inspect.iscoroutinefunction(tool_def.handler):
                    import asyncio

                    res_payload = asyncio.run(
                        asyncio.wait_for(
                            tool_def.handler(**arguments),
                            timeout=self.default_timeout_sec,
                        )
                    )
                else:
                    res_payload = tool_def.handler(**arguments)
            except Exception as exc:
                res_payload = {"error": str(exc)}

        result_queue.put(
            CompletedToolResult(
                tool_name=tool_name,
                arguments=arguments,
                result=res_payload,
                epoch=epoch,
            )
        )
        if on_complete is not None:
            on_complete(tool_name, res_payload)
        return res_payload

    def shutdown(self, wait: bool = False) -> None:
        self.executor.shutdown(wait=wait)
