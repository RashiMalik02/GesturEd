// src/App.jsx
import { useEffect } from 'react';
import { BrowserRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom';
import Auth from './components/Auth';
import Dashboard from './components/Dashboard';
import Lab from './components/Lab';
import { primeCsrf } from './api';
import './index.css';

function FadeRoutes() {
  const location = useLocation();
  return (
    <div key={location.pathname} className="route-fade">
      <Routes location={location}>
        <Route path="/" element={<Auth />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/lab" element={<Lab />} />
        {/* Catch-all: redirect unknown routes to login */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  );
}

export default function App() {
  // Prime the CSRF cookie once so login/register requests carry a valid token.
  useEffect(() => {
    primeCsrf();
  }, []);

  return (
    <BrowserRouter>
      <FadeRoutes />
    </BrowserRouter>
  );
}
