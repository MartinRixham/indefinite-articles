"""The `[email]` section of the config file."""

from dataclasses import dataclass, field
from email.message import EmailMessage
from email.utils import formatdate, getaddresses, make_msgid
from pathlib import Path

from .config_section import ConfigError, secret


@dataclass
class ServerConfig:
    host: str = ""
    port: int = 0
    security: str = "ssl"  # ssl | starttls | none
    username: str = ""
    password: str = ""

    @classmethod
    def from_section(cls, section: dict, default_port: int, base: Path) -> "ServerConfig":
        security = section.get("security", "ssl" if default_port in (465, 993) else "starttls")
        if security not in ("ssl", "starttls", "none"):
            raise ConfigError(f"security must be ssl, starttls or none (got {security!r})")
        return cls(
            host=section.get("host", ""),
            port=int(section.get("port", default_port)),
            security=security,
            username=section.get("username", ""),
            password=secret(section, "password", base),
        )


@dataclass
class EmailConfig:
    to: str = ""
    sender: str = ""
    smtp: ServerConfig = field(default_factory=ServerConfig)
    imap: ServerConfig = field(default_factory=ServerConfig)
    imap_folder: str = "INBOX"
    processed_folder: str = ""
    allowed_senders: list[str] = field(default_factory=list)
    send_acknowledgement: bool = True
    debug_info: bool = True  # append pipeline/scoring diagnostics to each digest

    @classmethod
    def from_section(cls, section: dict, base: Path) -> "EmailConfig":
        imap = section.get("imap", {})
        to = section.get("to", "")
        return cls(
            to=to,
            sender=section.get("from", ""),
            smtp=ServerConfig.from_section(section.get("smtp", {}), 587, base),
            imap=ServerConfig.from_section(imap, 993, base),
            imap_folder=imap.get("folder", "INBOX"),
            processed_folder=imap.get("processed_folder", ""),
            allowed_senders=[sender.lower() for sender in section.get("allowed_senders", [])]
                            or ([to.lower()] if to else []),
            send_acknowledgement=bool(section.get("send_acknowledgement", True)),
            debug_info=bool(section.get("debug_info", True)),
        )

    def new_message(self, kind: str) -> EmailMessage:
        """An empty message from `sender` to `to`, with Date and Message-ID set."""
        domain = self.sender.rsplit("@", 1)[-1].strip(">") if "@" in self.sender else "localhost"
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = self.to
        message["Date"] = formatdate(localtime=True)
        message["Message-ID"] = make_msgid(kind, domain=domain)
        return message

    def is_allowed_sender(self, message: EmailMessage) -> bool:
        addresses = [address.lower() for _, address in getaddresses(message.get_all("From", []))]
        return any(address in self.allowed_senders for address in addresses)
