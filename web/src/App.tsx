import { useState } from 'react'
import './App.css'

type QueryResponse =
  | { abstain: true; reason: string }
  | {
      abstain: false
      plan: Record<string, unknown>
      sql: string
      params: Record<string, unknown>
      evidence: Record<string, unknown>[]
      answer: string
    }

function App() {
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<QueryResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function submit() {
    if (!question.trim() || loading) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch('/api/query', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ question }),
      })
      if (!res.ok) {
        const body = await res.json().catch(() => null)
        throw new Error(body?.detail ?? res.statusText)
      }
      setResult(await res.json())
    } catch (e) {
      setError(String(e))
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="app">
      <h1>Boston Query Compiler</h1>
      <p className="subtitle">
        Ask a question about Boston 311 service requests, Vision Zero crashes, or building
        permits (2022–2024).
      </p>

      <div className="query-row">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && submit()}
          placeholder="How many potholes were reported in Dorchester in 2023?"
        />
        <button onClick={submit} disabled={loading || !question.trim()}>
          {loading ? 'Asking…' : 'Ask'}
        </button>
      </div>

      {error && <p className="error">{error}</p>}

      {result?.abstain && (
        <div className="card abstain">
          <h2>Abstaining</h2>
          <p>{result.reason}</p>
        </div>
      )}

      {result && !result.abstain && (
        <>
          <div className="card">
            <h2>Plan</h2>
            <pre>{JSON.stringify(result.plan, null, 2)}</pre>
          </div>

          <div className="card">
            <h2>SQL</h2>
            <pre>{result.sql}</pre>
            <pre className="params">{JSON.stringify(result.params)}</pre>
          </div>

          <div className="card">
            <h2>Evidence</h2>
            {result.evidence.length === 0 ? (
              <p>No rows.</p>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      {Object.keys(result.evidence[0]).map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {result.evidence.map((row, i) => (
                      <tr key={i}>
                        {Object.values(row).map((v, j) => (
                          <td key={j}>{String(v)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="card answer">
            <h2>Answer</h2>
            <p>{result.answer}</p>
          </div>
        </>
      )}
    </main>
  )
}

export default App
