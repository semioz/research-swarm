"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { FormEvent, useState } from "react";
import { api, AuthResponse, getErrorMessage, setAuth } from "../../lib/api";
import ThemeToggle from "../../components/ThemeToggle";

export default function LoginPage() {
  const router = useRouter();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      const auth = await api<AuthResponse>("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password })
      });
      setAuth(auth);
      router.replace("/chat");
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to sign in."));
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="auth-page">
      <ThemeToggle floating />
      <section className="auth-card">
        <div className="auth-brand">
          <span className="brand-mark">RS</span>
          <span>Research Swarm</span>
        </div>
        <div className="auth-heading">
          <p>Welcome back</p>
          <h1>Sign in to your workspace</h1>
        </div>
        <form className="auth-form" onSubmit={submit}>
          <label>
            Email
            <input type="email" value={email} onChange={(event) => setEmail(event.target.value)} required placeholder="you@university.edu" />
          </label>
          <label>
            Password
            <input type="password" value={password} onChange={(event) => setPassword(event.target.value)} required placeholder="Enter your password" />
          </label>
          {error && <div className="form-error">{error}</div>}
          <button className="primary-button" type="submit" disabled={loading}>
            {loading ? "Signing in..." : "Sign in"}
          </button>
        </form>
        <p className="auth-switch">
          New to Research Swarm? <Link href="/register">Create an account</Link>
        </p>
      </section>
    </main>
  );
}
