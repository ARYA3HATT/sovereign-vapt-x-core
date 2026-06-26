import { useState, useEffect } from 'react'
import { Shield, ShieldAlert, Terminal, FileDown, Search, Activity } from 'lucide-react'

function App() {
  const [targetIp, setTargetIp] = useState('')
  const [status, setStatus] = useState('idle') // idle, loading, complete, error
  const [logs, setLogs] = useState([])
  const [results, setResults] = useState(null)

  const addLog = (msg) => {
    setLogs(prev => [...prev, msg])
  }

  const initiateAudit = async () => {
    if (!targetIp) return
    
    setStatus('loading')
    setLogs([])
    setResults(null)
    
    addLog('[*] Initializing VAPT-X Sequence...')
    await new Promise(r => setTimeout(r, 800))
    addLog('[*] Initializing Nmap...')
    
    try {
      const response = await fetch('http://localhost:8000/api/audit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_ip: targetIp })
      })
      
      addLog('[*] Querying Vector Vault...')
      addLog('[*] Generating Remediation...')
      
      if (!response.ok) {
        throw new Error('Audit failed to complete.')
      }
      
      const data = await response.json()
      setResults(data)
      setStatus('complete')
      addLog('[+] Audit Completed Successfully.')
    } catch (err) {
      addLog(`[-] Error: ${err.message}`)
      setStatus('error')
    }
  }

  const downloadReport = async () => {
    if (!results) return
    try {
      const response = await fetch('http://localhost:8000/api/report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(results)
      })
      
      if (!response.ok) throw new Error('Failed to generate report')
      
      const blob = await response.blob()
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `vapt-x-report-${targetIp}.pdf`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
    } catch (err) {
      console.error(err)
      alert("Failed to download report.")
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-300 font-mono p-6">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-green-500/30 pb-4 mb-8">
        <div className="flex items-center gap-3 text-green-400">
          <ShieldAlert size={32} />
          <h1 className="text-2xl font-bold tracking-wider">VAPT-X: Autonomous Auditing Agent</h1>
        </div>
        <div className="flex items-center gap-2 bg-slate-900 border border-slate-700 px-4 py-1.5 rounded-full text-sm">
          <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></div>
          <span className="text-slate-400">Status: <span className="text-green-400 font-semibold">Air-Gapped / Secure</span></span>
        </div>
      </header>

      {/* Input Section */}
      <div className="max-w-3xl mx-auto mb-12">
        <div className="bg-slate-900 border border-slate-800 rounded-lg p-6 shadow-2xl shadow-green-900/10">
          <label className="block text-slate-400 mb-2 uppercase tracking-widest text-xs">Target IP Address / Domain</label>
          <div className="flex gap-4">
            <div className="relative flex-1">
              <Terminal className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" size={18} />
              <input 
                type="text" 
                className="w-full bg-slate-950 border border-slate-700 rounded p-3 pl-10 text-green-400 focus:outline-none focus:border-green-500 focus:ring-1 focus:ring-green-500 transition-all placeholder:text-slate-700"
                placeholder="e.g., 192.168.1.100 or scanme.nmap.org"
                value={targetIp}
                onChange={e => setTargetIp(e.target.value)}
                disabled={status === 'loading'}
              />
            </div>
            <button 
              onClick={initiateAudit}
              disabled={!targetIp || status === 'loading'}
              className="bg-green-600 hover:bg-green-500 text-slate-950 font-bold px-6 py-3 rounded flex items-center gap-2 disabled:opacity-50 transition-colors"
            >
              {status === 'loading' ? <Activity className="animate-spin" /> : <Search />}
              Initiate Autonomous Audit
            </button>
          </div>
        </div>
      </div>

      {/* Loading State / Terminal logs */}
      {(status === 'loading' || status === 'error' || (status === 'complete' && logs.length > 0)) && (
        <div className="max-w-3xl mx-auto mb-8 bg-black border border-slate-800 rounded-lg p-4 font-mono text-sm">
          <div className="flex items-center gap-2 mb-3 border-b border-slate-800 pb-2">
            <div className="w-3 h-3 rounded-full bg-red-500"></div>
            <div className="w-3 h-3 rounded-full bg-yellow-500"></div>
            <div className="w-3 h-3 rounded-full bg-green-500"></div>
            <span className="text-slate-500 text-xs ml-2">vaptx-term</span>
          </div>
          {logs.map((log, i) => (
            <div key={i} className={log.startsWith('[-]') ? 'text-red-400' : 'text-slate-300'}>
              {log}
            </div>
          ))}
          {status === 'loading' && <span className="terminal-loader inline-block w-2 h-4 bg-green-500 ml-1 translate-y-1"></span>}
        </div>
      )}

      {/* Results Dashboard */}
      {status === 'complete' && results && (
        <div className="animate-in fade-in slide-in-from-bottom-4 duration-700">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-xl font-bold text-slate-200 flex items-center gap-2">
              <Shield className="text-green-400" /> Audit Results Dashboard
            </h2>
            <button 
              onClick={downloadReport}
              className="flex items-center gap-2 bg-slate-800 hover:bg-slate-700 text-slate-200 px-4 py-2 rounded text-sm transition-colors border border-slate-600"
            >
              <FileDown size={16} />
              Download Official PDF Report
            </button>
          </div>
          
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Left Column: Scan Raw */}
            <div className="bg-slate-900 border border-slate-800 rounded-lg flex flex-col overflow-hidden">
              <div className="bg-slate-950 border-b border-slate-800 px-4 py-2 text-xs text-slate-500 uppercase tracking-widest">Raw Scan Output</div>
              <div className="p-4 flex-1 overflow-auto max-h-[600px]">
                <pre className="text-xs text-blue-400 whitespace-pre-wrap font-mono">
                  {results.scan_raw}
                </pre>
              </div>
            </div>

            {/* Right Column: Remediation */}
            <div className="bg-slate-900 border border-slate-800 rounded-lg flex flex-col overflow-hidden">
              <div className="bg-slate-950 border-b border-slate-800 px-4 py-2 text-xs text-slate-500 uppercase tracking-widest flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-blue-500"></span> AI Remediation Strategy
              </div>
              <div className="p-4 flex-1 overflow-auto max-h-[600px]">
                <div className="text-sm text-slate-300 whitespace-pre-wrap font-mono leading-relaxed prose prose-invert max-w-none">
                  {results.remediation}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
