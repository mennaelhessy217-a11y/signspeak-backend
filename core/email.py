import os
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart


def send_otp_email(email: str, code: str) -> None:
    """
    Send an OTP verification code via email using SMTP.
    Falls back to printing to console if environment variables are not set
    or if the email sending fails (for development/testing).
    """
    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = os.getenv("SMTP_PORT", "587")
    smtp_username = os.getenv("SMTP_USERNAME")
    smtp_password = os.getenv("SMTP_PASSWORD")
    smtp_sender = os.getenv("SMTP_SENDER")

    # Fallback: if env vars are not set, print to console
    if not all([smtp_host, smtp_username, smtp_password, smtp_sender]):
        _print_code(email, code)
        return

    try:
        smtp_port = int(smtp_port)
        subject = "SignSpeak - Verification Code"
        body = f"""
        <html>
        <body style="font-family: Arial, sans-serif; padding: 20px;">
            <h2>SignSpeak Verification Code</h2>
            <p>Your verification code is:</p>
            <h1 style="color: #F4D787; font-size: 48px; letter-spacing: 8px; text-align: center;">{code}</h1>
            <p>This code will expire in 15 minutes.</p>
            <p>If you did not request this code, please ignore this email.</p>
        </body>
        </html>
        """

        message = MIMEMultipart("alternative")
        message["Subject"] = subject
        message["From"] = smtp_sender
        message["To"] = email
        message.attach(MIMEText(body, "html"))

        context = ssl.create_default_context()

        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls(context=context)
            server.login(smtp_username, smtp_password)
            server.sendmail(smtp_sender, email, message.as_string())

        print(f"[EMAIL] Verification code sent to {email}")
    except Exception as e:
        print(f"[EMAIL] Failed to send email to {email}: {e}")
        _print_code(email, code)


def _print_code(email: str, code: str) -> None:
    """Print the verification code to the console as a fallback."""
    print(f"\n" + "=" * 30)
    print(f"[EMAIL] MOCK EMAIL SENT TO: {email}")
    print(f"[OTP] YOUR VERIFICATION CODE: {code}")
    print("=" * 30 + "\n")
