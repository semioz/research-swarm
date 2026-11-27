"use client";

import { useEffect, useState } from "react";

type Props = {
  floating?: boolean;
};

export default function ThemeToggle({ floating = false }: Props) {
  const [dark, setDark] = useState(true);

  useEffect(() => {
    const savedTheme = window.localStorage.getItem("research_swarm_theme");
    const nextDark = savedTheme ? savedTheme === "dark" : true;
    document.documentElement.dataset.theme = nextDark ? "dark" : "light";
    setDark(nextDark);
  }, []);

  function toggleTheme() {
    const nextDark = !dark;
    document.documentElement.dataset.theme = nextDark ? "dark" : "light";
    window.localStorage.setItem("research_swarm_theme", nextDark ? "dark" : "light");
    setDark(nextDark);
  }

  return (
    <button
      className={`theme-toggle ${floating ? "floating" : ""}`}
      type="button"
      onClick={toggleTheme}
      aria-label={`Switch to ${dark ? "light" : "dark"} theme`}
      title={`Switch to ${dark ? "light" : "dark"} theme`}
    >
      <span>{dark ? "◐" : "◑"}</span>
      {floating && <span>{dark ? "Light theme" : "Dark theme"}</span>}
    </button>
  );
}
