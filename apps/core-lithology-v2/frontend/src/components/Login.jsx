import React, { useState } from 'react'
import { supabase } from '../lib/supabase'

function Login() {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [mode, setMode] = useState('login') // login | signup

  const handleEmail = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)

    const fn = mode === 'signup'
      ? supabase.auth.signUp({ email, password })
      : supabase.auth.signInWithPassword({ email, password })

    const { error } = await fn
    if (error) setError(error.message)
    setLoading(false)
  }

  return (
    <div className="min-h-screen flex items-center justify-center p-4" style={{ background: 'linear-gradient(135deg, #1E1E2E 0%, #2E46BD 100%)' }}>
      <div className="w-full max-w-md">
        {/* Logo & Brand */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl mb-4" style={{ background: '#527CFB' }}>
            <svg className="w-9 h-9 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.8} d="M20 7l-8-4-8 4m16 0l-8 4m8-4v10l-8 4m0-10L4 7m8 4v10M4 7v10l8 4" />
            </svg>
          </div>
          <h1 className="text-3xl font-bold text-white tracking-tight">Core AI</h1>
          <p className="mt-1.5 text-sm" style={{ color: '#9CA3C0' }}>AI-powered drill core analysis</p>
        </div>

        {/* Card */}
        <div className="bg-white rounded-2xl shadow-2xl p-8">
          <h2 className="text-lg font-semibold text-center mb-6" style={{ color: '#2D2D3D' }}>
            {mode === 'login' ? 'Вход в систему' : 'Регистрация'}
          </h2>

          <form onSubmit={handleEmail} className="space-y-4">
            <div>
              <label className="block text-sm font-medium mb-1" style={{ color: '#5A5A6E' }}>Email</label>
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                className="w-full px-4 py-3 border border-gray-200 rounded-xl outline-none transition"
                style={{ '--tw-ring-color': '#527CFB' }}
                onFocus={(e) => { e.target.style.borderColor = '#527CFB'; e.target.style.boxShadow = '0 0 0 2px rgba(82,124,251,0.2)' }}
                onBlur={(e) => { e.target.style.borderColor = '#e5e7eb'; e.target.style.boxShadow = 'none' }}
                placeholder="you@company.com"
              />
            </div>
            <div>
              <label className="block text-sm font-medium mb-1" style={{ color: '#5A5A6E' }}>Пароль</label>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                minLength={6}
                className="w-full px-4 py-3 border border-gray-200 rounded-xl outline-none transition"
                onFocus={(e) => { e.target.style.borderColor = '#527CFB'; e.target.style.boxShadow = '0 0 0 2px rgba(82,124,251,0.2)' }}
                onBlur={(e) => { e.target.style.borderColor = '#e5e7eb'; e.target.style.boxShadow = 'none' }}
                placeholder="Минимум 6 символов"
              />
            </div>

            {error && (
              <div className="bg-red-50 text-red-600 text-sm px-4 py-3 rounded-xl">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full text-white py-3 rounded-xl font-medium transition disabled:opacity-50"
              style={{ background: loading ? '#9CA3C0' : '#527CFB' }}
              onMouseEnter={(e) => { if (!loading) e.target.style.background = '#2E46BD' }}
              onMouseLeave={(e) => { if (!loading) e.target.style.background = '#527CFB' }}
            >
              {loading ? '...' : mode === 'login' ? 'Войти' : 'Создать аккаунт'}
            </button>
          </form>

          <p className="text-center text-sm mt-4" style={{ color: '#5A5A6E' }}>
            {mode === 'login' ? (
              <>Нет аккаунта?{' '}
                <button onClick={() => setMode('signup')} className="font-medium hover:underline" style={{ color: '#527CFB' }}>
                  Зарегистрироваться
                </button>
              </>
            ) : (
              <>Уже есть аккаунт?{' '}
                <button onClick={() => setMode('login')} className="font-medium hover:underline" style={{ color: '#527CFB' }}>
                  Войти
                </button>
              </>
            )}
          </p>
        </div>

        <div className="text-center mt-6">
          <p className="text-xs" style={{ color: 'rgba(255,255,255,0.4)' }}>
            BTS Digital &middot; Core AI Platform
          </p>
        </div>
      </div>
    </div>
  )
}

export default Login
