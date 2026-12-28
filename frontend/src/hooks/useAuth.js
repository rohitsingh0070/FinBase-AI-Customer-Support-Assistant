import { useCallback, useEffect, useState } from "react";
import {
  fetchCurrentUser,
  loginUser,
  logoutUser,
  refreshAuthSession,
  registerUser,
} from "../services/api.js";

const SESSION_FLAG_KEY = "finbase_session_active";

function hasActiveTabSession() {
  try {
    return window.sessionStorage.getItem(SESSION_FLAG_KEY) === "1";
  } catch {
    return false;
  }
}

function setActiveTabSession(active) {
  try {
    if (active) {
      window.sessionStorage.setItem(SESSION_FLAG_KEY, "1");
    } else {
      window.sessionStorage.removeItem(SESSION_FLAG_KEY);
    }
  } catch {
    // Ignore storage access errors.
  }
}

/**
 * Restores and manages authenticated user state using HttpOnly cookies.
 * Requires explicit sign-in when opened in a new browser tab/session so the
 * Login page is always shown first, while keeping same-tab refreshes logged in.
 * Never stores tokens or passwords in localStorage or sessionStorage.
 */
export function useAuth() {
  const [user, setUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authError, setAuthError] = useState(null);

  const restoreSession = useCallback(async () => {
    // When opening the app link fresh in a new tab, show Login page first.
    if (!hasActiveTabSession()) {
      setUser(null);
      setAuthLoading(false);
      return;
    }

    setAuthLoading(true);
    try {
      const profile = await fetchCurrentUser();
      setUser(profile);
    } catch (err) {
      if (err?.status === 401) {
        try {
          const refreshed = await refreshAuthSession();
          setUser(refreshed.user);
        } catch {
          setActiveTabSession(false);
          setUser(null);
        }
      } else {
        setActiveTabSession(false);
        setUser(null);
      }
    } finally {
      setAuthLoading(false);
    }
  }, []);

  useEffect(() => {
    restoreSession();
  }, [restoreSession]);

  const login = useCallback(async (email, password) => {
    setAuthError(null);
    const data = await loginUser({ email, password });
    setActiveTabSession(true);
    setUser(data.user);
    return data.user;
  }, []);

  const register = useCallback(async (full_name, email, password) => {
    setAuthError(null);
    const data = await registerUser({ full_name, email, password });
    // Require explicit sign-in after registration instead of auto-login.
    try {
      await logoutUser();
    } catch {
      // Ignore logout failure; user state remains unauthenticated.
    }
    setActiveTabSession(false);
    setUser(null);
    return data.user;
  }, []);

  const logout = useCallback(async () => {
    try {
      await logoutUser();
    } catch {
      // Clear local state regardless of network failure.
    } finally {
      setActiveTabSession(false);
      setUser(null);
      setAuthError(null);
    }
  }, []);

  return {
    user,
    authLoading,
    authError,
    setAuthError,
    login,
    register,
    logout,
    restoreSession,
  };
}
