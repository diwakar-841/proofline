import { useEffect, useState } from "react";

/** Tracks a CSS media query (e.g. to know whether the sidebar is docked). */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => (typeof window !== "undefined" && window.matchMedia ? window.matchMedia(query).matches : false));
  useEffect(() => {
    if (!window.matchMedia) return;
    const list = window.matchMedia(query);
    const onChange = () => setMatches(list.matches);
    onChange();
    list.addEventListener("change", onChange);
    return () => list.removeEventListener("change", onChange);
  }, [query]);
  return matches;
}

/** Same breakpoint as `.drawer` in index.css: at this width the sidebar is permanently docked. */
export const DOCKED_SIDEBAR_QUERY = "(min-width: 1100px)";
