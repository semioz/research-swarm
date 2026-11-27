"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { ReactNode, useEffect, useState } from "react";
import { clearAuth, getToken } from "../lib/api";
import ThemeToggle from "./ThemeToggle";

type Props = {
  children: ReactNode;
};

const items = [
  { href: "/chat", label: "Research", icon: "chat" },
  { href: "/papers", label: "Library", icon: "paper" },
  { href: "/experiments", label: "Experiments", icon: "chart" }
];

export default function AppShell({ children }: Props) {
  const pathname = usePathname();
  const router = useRouter();
  const [userName, setUserName] = useState("Researcher");

  useEffect(() => {
    const handleAuthExpired = () => router.replace("/login");
    window.addEventListener("research-swarm-auth-expired", handleAuthExpired);
    if (!getToken()) {
      router.replace("/login");
    } else {
      const raw = window.localStorage.getItem("research_swarm_user");
      if (raw) {
        const user = JSON.parse(raw) as { full_name?: string | null; email?: string };
        setUserName(user.full_name || user.email || "Researcher");
      }
    }
    return () => window.removeEventListener("research-swarm-auth-expired", handleAuthExpired);
  }, [router]);

  function logout() {
    clearAuth();
    router.replace("/login");
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <Link className="brand" href="/chat" aria-label="Research Swarm home">
          <span className="brand-mark">RS</span>
          <span>Research Swarm</span>
        </Link>
        <nav className="nav-list" aria-label="Primary navigation">
          {items.map((item) => (
            <Link
              key={item.href}
              className={`nav-item ${pathname === item.href ? "active" : ""}`}
              href={item.href}
            >
              <Icon name={item.icon} />
              <span>{item.label}</span>
            </Link>
          ))}
        </nav>
        <ThemeToggle floating />
        <div className="sidebar-footer">
          <div className="avatar">{userName.slice(0, 1).toUpperCase()}</div>
          <div className="user-copy">
            <strong>{userName}</strong>
            <span>Workspace</span>
          </div>
          <button className="icon-button" onClick={logout} aria-label="Log out">
            <Icon name="logout" />
          </button>
        </div>
      </aside>
      <section className="app-content">{children}</section>
    </main>
  );
}

function Icon({ name }: { name: string }) {
  const common = {
    width: 20,
    height: 20,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const
  };
  if (name === "chat") {
    return <svg {...common}><path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4Z" /><path d="M8 9h8M8 13h5" /></svg>;
  }
  if (name === "paper") {
    return <svg {...common}><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z" /><path d="M14 2v6h6M8 13h8M8 17h8M8 9h2" /></svg>;
  }
  if (name === "chart") {
    return <svg {...common}><path d="M3 3v18h18" /><path d="m7 16 4-5 3 3 5-7" /></svg>;
  }
  return <svg {...common}><path d="M10 17l5-5-5-5M15 12H3M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4" /></svg>;
}
