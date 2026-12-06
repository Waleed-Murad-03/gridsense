// Local choices (feeder, accuracy window) live in the page URL: ?feeder=F06&window=test
// so a view can be bookmarked or shared. No router exists yet, so this uses the History API.
import { useCallback, useEffect, useState } from "react";

export function useUrlParam<T extends string>(name: string, fallback: T, isValid: (v: string | null) => v is T) {
  const read = useCallback((): T => {
    const v = new URLSearchParams(window.location.search).get(name);
    return isValid(v) ? v : fallback;
  }, [name, fallback, isValid]);

  const [value, setValue] = useState<T>(read);

  useEffect(() => {
    const onPop = () => setValue(read());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [read]);

  const update = useCallback((next: T) => {
    const params = new URLSearchParams(window.location.search);
    params.set(name, next);
    window.history.replaceState(window.history.state, "", `${window.location.pathname}?${params.toString()}`);
    setValue(next);
  }, [name]);

  return [value, update] as const;
}
