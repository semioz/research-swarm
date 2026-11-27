"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { FormEvent, useState } from "react";
import { api, AuthResponse, getErrorMessage, setAuth } from "../../lib/api";
import ThemeToggle from "../../components/ThemeToggle";

export default function RegisterPage() {
  const router = useRouter();
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      const auth = await api<AuthResponse>("/api/v1/auth/register", {
        method: "POST",
        body: JSON.stringify({
          email,
          password,
          full_name: fullName.trim() || null
        })
      });
      setAuth(auth);
      router.replace("/chat");
    } catch (caught) {
      setError(getErrorMessage(caught, "Unable to create account."));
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
          <p>Create workspace</p>
          <h1>Start your research</h1>
        </div>
        <form className="auth-form" onSubmit={submit}>
          <label>
            Full name
            <input value={fullName} onChange={(event) => setFullName(event.target.value)} placeholder="Ada Lovelace" />
          </label>
          <label>
            Email
            <input type="email" value={email} onChange={(event) => setEmail(event.target.value)} required placeholder="you@university.edu" />
          </label>
          <label>
            Password
            <input type="password" value={password} onChange={(event) => setPassword(event.target.value)} required minLength={8} placeholder="At least 8 characters" />
          </label>
          {error && <div className="form-error">{error}</div>}
          <button className="primary-button" type="submit" disabled={loading}>
            {loading ? "Creating account..." : "Create account"}
          </button>
        </form>
        <p className="auth-switch">
          Already have an account? <Link href="/login">Sign in</Link>
        </p>
      </section>
    </main>
  );
}
