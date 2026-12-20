"""What Data Thistle's terms ask to be shown with its listings: its logo, and links to its site and
to the page where events are added and updated."""

from .section import Link

LOGO_URL = "https://d2bxvx26nh1pwg.cloudfront.net/img/common/apple-touch-icon.png"
CREDITS = (
    Link("Theatre and exhibition listings from Data Thistle", "Theatre and exhibition listings from Data Thistle",
         "https://www.datathistle.com", LOGO_URL),
    Link("Add or update an event", "Add or update an event", "https://www.datathistle.com/update/event-listing/"),
)
