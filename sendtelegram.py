# Copyright (c) 2013 Calin Crisan
# This file is part of motionEye.
#
# motionEye is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import requests
import logging

TELEGRAM_API_BASE = 'https://api.telegram.org/bot{api_key}/{method}'

def send_message(api_key: str, chat_id: str, message: str):
    """Send a plain text message via Telegram bot."""
    url = TELEGRAM_API_BASE.format(api_key=api_key, method='sendMessage')
    resp = requests.post(url, data={'chat_id': chat_id, 'text': message})
    resp.raise_for_status()
    logging.info('Telegram message sent')
    return resp.json()

def send_photo(api_key: str, chat_id: str, image_path: str, caption: str = ''):
    """Send a photo with an optional caption via Telegram bot."""
    url = TELEGRAM_API_BASE.format(api_key=api_key, method='sendPhoto')
    with open(image_path, 'rb') as f:
        resp = requests.post(url, data={'chat_id': chat_id, 'caption': caption}, files={'photo': f})
    resp.raise_for_status()
    logging.info('Telegram photo sent')
    return resp.json()