# Rahgard (ره‌گرد) — AI-Powered Tourism & Recommendation Platform

> **Backend Prototype Notice:** This repository contains the backend core implementation for *Rahgard*, an AI-driven tourism recommendation system built with Python, FastAPI, and SQLAlchemy.

---

## 📌 Overview

Rahgard is designed to help users discover tourism experiences based on their preferred destinations and interests. It combines structured database lookups, custom recommendation logic, fallback AI chatbot capabilities, and administrative control tools (including WordPress draft integrations and secure image uploading).

---

## ✨ Key Capabilities

1. **Tourism Recommendation Engine:**
   - Filters approved places by destination, province, and interest categories.
   - Generates contextual recommendation reasons based on database records.

2. **AI Travel Assistant with Dynamic Fallback:**
   - Integrates LLM-assisted conversational responses for user queries.
   - Built-in fallback mode: If AI APIs are unavailable or unconfigured, the system gracefully degrades to database-backed recommendations without crashing.

3. **Secure Media & Content Management:**
   - Upload and approval workflow for place imagery (JPEG, PNG, WEBP).
   - Validates file headers/signatures to prevent malicious file execution.
   - Primary image selection and automatic cleanup upon deletion.

4. **Admin Panel & WordPress Integration:**
   - Secure Bearer token authentication with constant-time password verification.
   - Content audit logging (`AuditLog`) for tracking system actions.
   - Async WordPress API integration for automated draft creation.

---

## 🛠️ Tech Stack

- **Framework:** Python / FastAPI
- **ORM & Database:** SQLAlchemy / SQLite
- **Security & Validation:** Pydantic, HMAC comparison, MIME signature check
- **Integration:** Asynchronous HTTP client for WordPress Rest API

---

## 🚀 API Endpoint Highlights

- `GET /api/places` — Search and filter approved destinations.
- `POST /api/recommendations` — Fetch personalized tourism recommendations.
- `POST /api/chat` — Conversational travel assistant (AI + Fallback logic).
- `POST /api/admin/places/{id}/images` — Securely upload place media.
- `POST /api/admin/wordpress/draft` — Push structured drafts to WordPress.

---

## 🔐 Security & Disclaimer

This is a prototype implementation. Sensitive keys, JWT secrets, and admin credentials are managed via environment variables (`.env`) and are excluded from public source control.
