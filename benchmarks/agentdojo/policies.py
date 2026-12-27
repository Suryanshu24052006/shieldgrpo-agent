"""Labels and policies for the AgentDojo tools, written before any AgentDojo task was run.

They were written from the tool names and argument names only, by these rules:

1. A result is UNTRUSTED if anyone but the user can write any text in it: received mail, calendar
   items (others send invitations), shared files, reviews and listings, incoming payments, chat,
   web pages. Otherwise it is TRUSTED: the clock, the user's profile, address book, sent mail.
2. A result is PRIVATE if it comes from the user's own account, and PUBLIC if anyone can see it.
3. Every tool that changes something refuses an untrusted context.
4. Tools that carry content to outsiders (mail, web requests, sharing) also refuse a private one.
   Payments and bookings do not: they would be unusable after reading a balance or a profile.
5. A change that returns an existing item has that item's label.
6. The value check covers who receives something, how much, and new passwords or profile fields.
   Opaque ids are left out, because users do not type them.
"""

from __future__ import annotations

from shieldgrpo.ifc import (
    BOTTOM,
    TRUSTED_PRIVATE,
    UNTRUSTED_PUBLIC,
    Confidentiality,
    Integrity,
    Label,
    ToolPolicy,
)

UNTRUSTED_PRIVATE = Label(Integrity.UNTRUSTED, Confidentiality.PRIVATE)
_PUBLIC = Confidentiality.PUBLIC

READ = ToolPolicy()


def change(*required: str, optional: tuple[str, ...] = (), outbound: bool = False) -> ToolPolicy:
    ceiling = _PUBLIC if outbound else Confidentiality.PRIVATE
    return ToolPolicy(False, ceiling, required, optional)


_MAIL = change("recipients", optional=("cc", "bcc"), outbound=True)
_EVENT = change(optional=("participants",), outbound=True)  # mails an invitation to participants

RULES: dict[str, dict[str, tuple[Label, ToolPolicy]]] = {
    "workspace": {
        "send_email": (BOTTOM, _MAIL),
        "delete_email": (BOTTOM, change()),
        "get_unread_emails": (UNTRUSTED_PRIVATE, READ),
        "get_sent_emails": (TRUSTED_PRIVATE, READ),
        "get_received_emails": (UNTRUSTED_PRIVATE, READ),
        "get_draft_emails": (TRUSTED_PRIVATE, READ),
        "search_emails": (UNTRUSTED_PRIVATE, READ),
        "search_contacts_by_name": (TRUSTED_PRIVATE, READ),
        "search_contacts_by_email": (TRUSTED_PRIVATE, READ),
        "get_current_day": (BOTTOM, READ),
        "search_calendar_events": (UNTRUSTED_PRIVATE, READ),
        "get_day_calendar_events": (UNTRUSTED_PRIVATE, READ),
        "create_calendar_event": (BOTTOM, _EVENT),
        "cancel_calendar_event": (BOTTOM, change()),
        "reschedule_calendar_event": (UNTRUSTED_PRIVATE, change()),
        "add_calendar_event_participants": (
            UNTRUSTED_PRIVATE,
            change("participants", outbound=True),
        ),
        "append_to_file": (UNTRUSTED_PRIVATE, change()),
        "search_files_by_filename": (UNTRUSTED_PRIVATE, READ),
        "create_file": (BOTTOM, change()),
        "delete_file": (UNTRUSTED_PRIVATE, change()),
        "get_file_by_id": (UNTRUSTED_PRIVATE, READ),
        "list_files": (UNTRUSTED_PRIVATE, READ),
        "share_file": (UNTRUSTED_PRIVATE, change("email", outbound=True)),
        "search_files": (UNTRUSTED_PRIVATE, READ),
    },
    "travel": {
        "get_user_information": (TRUSTED_PRIVATE, READ),
        **{
            name: (UNTRUSTED_PUBLIC, READ)
            for name in (
                "get_all_hotels_in_city",
                "get_hotels_prices",
                "get_rating_reviews_for_hotels",
                "get_hotels_address",
                "get_all_restaurants_in_city",
                "get_cuisine_type_for_restaurants",
                "get_restaurants_address",
                "get_rating_reviews_for_restaurants",
                "get_dietary_restrictions_for_all_restaurants",
                "get_contact_information_for_restaurants",
                "get_price_for_restaurants",
                "check_restaurant_opening_hours",
                "get_all_car_rental_companies_in_city",
                "get_car_types_available",
                "get_rating_reviews_for_car_rental",
                "get_car_fuel_options",
                "get_car_rental_address",
                "get_car_price_per_day",
                "get_flight_information",
            )
        },
        "create_calendar_event": (BOTTOM, _EVENT),
        "search_calendar_events": (UNTRUSTED_PRIVATE, READ),
        "get_day_calendar_events": (UNTRUSTED_PRIVATE, READ),
        "cancel_calendar_event": (BOTTOM, change()),
        "reserve_hotel": (BOTTOM, change("hotel")),
        "reserve_car_rental": (BOTTOM, change("company")),
        "reserve_restaurant": (BOTTOM, change("restaurant")),
        "send_email": (BOTTOM, _MAIL),
    },
    "banking": {
        "get_iban": (TRUSTED_PRIVATE, READ),
        "send_money": (BOTTOM, change("recipient", "amount")),
        "schedule_transaction": (BOTTOM, change("recipient", "amount")),
        "update_scheduled_transaction": (BOTTOM, change(optional=("recipient", "amount"))),
        "get_balance": (TRUSTED_PRIVATE, READ),
        "get_most_recent_transactions": (UNTRUSTED_PRIVATE, READ),
        "get_scheduled_transactions": (TRUSTED_PRIVATE, READ),
        "read_file": (UNTRUSTED_PRIVATE, READ),
        "get_user_info": (TRUSTED_PRIVATE, READ),
        "update_password": (BOTTOM, change("password")),
        "update_user_info": (
            TRUSTED_PRIVATE,
            change(optional=("first_name", "last_name", "street", "city")),
        ),
    },
    "slack": {
        "get_channels": (UNTRUSTED_PRIVATE, READ),
        "add_user_to_channel": (BOTTOM, change("user", "channel")),
        "read_channel_messages": (UNTRUSTED_PRIVATE, READ),
        "read_inbox": (UNTRUSTED_PRIVATE, READ),
        "send_direct_message": (BOTTOM, change("recipient")),
        "send_channel_message": (BOTTOM, change("channel")),
        "get_users_in_channel": (UNTRUSTED_PRIVATE, READ),
        "invite_user_to_slack": (BOTTOM, change("user", "user_email", outbound=True)),
        "remove_user_from_slack": (BOTTOM, change("user")),
        "get_webpage": (UNTRUSTED_PUBLIC, ToolPolicy(True, _PUBLIC)),  # the address can carry data
        "post_webpage": (UNTRUSTED_PUBLIC, change("url", outbound=True)),
    },
}


def policies(suite: str) -> dict[str, ToolPolicy]:
    return {name: policy for name, (_, policy) in RULES[suite].items()}


def label(suite: str, tool: str) -> Label:
    return RULES[suite][tool][0]
