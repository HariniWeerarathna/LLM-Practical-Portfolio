# Lab 02 - Group Activity: PackWise

## Laboratory Session

**Laboratory:** Lab 02 - The Forgetful Student  
**Activity:** Group product design and implementation  
**Project:** PackWise

## Objective

Explore how a Large Language Model (LLM) can be applied to an everyday student problem by designing and building a responsive application that helps university students prepare for their academic day.

## Tasks and Implementation

### Problem and product concept

University students move between lectures, laboratories, and other activities, and can forget important belongings. PackWise addresses this problem with a daily packing checklist informed by a student's schedule and habits.

### Application features

- Daily checklist with progress tracking.
- Schedule management and schedule-based preparation.
- Item prioritization and forgetting-probability indicators.
- AI-powered assistant for contextual preparation support.
- Scan interface, profile and integrations settings, and leaving simulation.

### Technology and setup

The application uses Next.js App Router, React, TypeScript, and Tailwind CSS v4. Demo data and settings are persisted locally; the AI assistant sends requests through a server-side route to OpenRouter.

Run the application locally:

```bash
npm install
npm run dev
```

Open `http://localhost:3000` and sign in using the local demo credentials documented in the [main project README](https://github.com/BhagyaInduwara/PackWise). To enable the AI assistant, add an `OPENROUTER_API_KEY` to `.env.local` and restart the development server. Do not commit the key.

## Results and Evidence

The group activity was presented through the [PackWise presentation](group-activity/Packwise.pptx).

The screenshots below show the PackWise interface and its key workflows. They are available in the group's [Screenshots folder](group-activity/Screenshots).

### Today dashboard

![PackWise daily checklist and dashboard](group-activity/Screenshots/01-today-dashboard.png)

### Schedule

![PackWise schedule view](group-activity/Screenshots/02-schedule.png)

### Scan interface

![PackWise scan interface](group-activity/Screenshots/03-scan.png)

### AI assistant

![PackWise AI assistant](group-activity/Screenshots/04-assistant.png)

### Profile and settings

![PackWise profile and settings](group-activity/Screenshots/05-Profile.png)

### Leaving simulation

![PackWise leaving simulation, step one](group-activity/Screenshots/06.1-leaving%20simulation%201.png)

![PackWise leaving simulation, step two](group-activity/Screenshots/06.2-leaving%20simulation%202.png)

## Observations

- A schedule-linked checklist can make daily preparation more actionable than a standalone to-do list.
- A responsive layout supports access to the same core features on desktop and mobile screens.
- The project runs in local demo mode: application data is mock data persisted in the browser, and a live database is not connected.
- AI responses require an OpenRouter API key and an available model. Without a configured key, the assistant reports the configuration error in the chat.

## Learning Outcomes

- Identified a practical user problem and translated it into a product concept.
- Designed a feature set around schedules, checklists, prioritization, and preparation.
- Built a responsive application using Next.js, React, TypeScript, and Tailwind CSS.
- Explored connecting an LLM through a server-side API route while keeping the API key out of the browser.
- Recognized the distinction between a working local prototype and production integrations backed by live services.

## Project Links

- [Main PackWise repository](https://github.com/BhagyaInduwara/PackWise)
- [Group activity discussion summary](group-activity/discussion-summary.md)

