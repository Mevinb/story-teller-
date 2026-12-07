import { useCallback, useEffect, useRef, useState } from "react";
import { api, message } from "./api";

export function useResource<T>(path: string | null) {
  const [data, updateData] = useState<T>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [revision, setRevision] = useState(0);
  const request = useRef<{ sequence: number; controller?: AbortController }>({
    sequence: 0,
  });
  const reload = useCallback(() => setRevision((n) => n + 1), []);
  const setData = useCallback<typeof updateData>((value) => {
    // A mutation response supersedes any older status read still in flight.
    request.current.sequence += 1;
    request.current.controller?.abort();
    updateData(value);
    setLoading(false);
    setError("");
  }, []);
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    const sequence = ++request.current.sequence;
    request.current.controller = controller;
    setLoading(true);
    api<T>(path, { signal: controller.signal })
      .then((value) => {
        if (
          !controller.signal.aborted &&
          request.current.sequence === sequence
        ) {
          updateData(value);
          setError("");
        }
      })
      .catch((e) => {
        if (!controller.signal.aborted && request.current.sequence === sequence)
          setError(message(e));
      })
      .finally(() => {
        if (!controller.signal.aborted && request.current.sequence === sequence)
          setLoading(false);
      });
    return () => controller.abort();
  }, [path, revision]);
  return { data, error, loading, reload, setData };
}
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const lock = useRef(false);
  const run = async (action: () => Promise<void>) => {
    if (lock.current) return;
    lock.current = true;
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      setError(message(e));
    } finally {
      lock.current = false;
      setBusy(false);
    }
  };
  return { busy, error, run, setError };
}
